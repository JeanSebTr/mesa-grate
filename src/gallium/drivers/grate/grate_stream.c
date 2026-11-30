/*
 * Copyright (c) 2016-2017 Dmitry Osipenko <digetx@gmail.com>
 * Copyright (C) 2012-2013 NVIDIA Corporation.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS\n", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *
 * Authors:
 *    Arto Merilainen <amerilainen@nvidia.com>
 */

#include <linux/errno.h>
#include <linux/types.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include <xf86drm.h>

#include "util/libsync.h"

#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#include "util/macros.h"
#include <unistd.h>
#include <fcntl.h>

#include "host1x01_hardware.h"
#include "hw_host1x01_uclass.h"
#include "grate_stream.h"

#define ErrorMsg(fmt, args...) \
    fprintf(stderr, "%s:%d/%s(): " fmt, \
            __FILE__, __LINE__, __func__, ##args)

/*
 * grate_stream_create(channel)
 *
 * Create a stream for given channel. This function preallocates several
 * command buffers for later usage to improve performance. Streams are
 * used for generating command buffers opcode by opcode using
 * grate_stream_push().
 */

int
grate_stream_create(struct drm_tegra *drm,
                    struct drm_tegra_channel *channel,
                    struct grate_stream *stream,
                    uint32_t words_num)
{
   stream->status    = GRATE_STREAM_FREE;
   stream->channel   = channel;
   stream->num_words = words_num;
   stream->drm_fd    = drm_tegra_get_fd(drm);
   stream->in_fence_fd = -1;

   /* the out syncobj starts signalled: nothing was submitted yet */
   if (drm_tegra_has_channel_uapi(drm) &&
       drmSyncobjCreate(stream->drm_fd, DRM_SYNCOBJ_CREATE_SIGNALED,
                        &stream->syncobj_out) == 0 &&
       drmSyncobjCreate(stream->drm_fd, 0, &stream->syncobj_in) != 0) {
      drmSyncobjDestroy(stream->drm_fd, stream->syncobj_out);
      stream->syncobj_out = 0;
   }

   return 0;
}

/*
 * grate_stream_destroy(stream)
 *
 * Destroy the given stream object. All resrouces are released.
 */

void
grate_stream_destroy(struct grate_stream *stream)
{
   if (!stream)
      return;

   grate_stream_finish(stream);
   if (stream->in_fence_fd >= 0)
      close(stream->in_fence_fd);
   if (stream->syncobj_out) {
      drmSyncobjDestroy(stream->drm_fd, stream->syncobj_out);
      drmSyncobjDestroy(stream->drm_fd, stream->syncobj_in);
   }
   drm_tegra_job_free(stream->job);
   for (unsigned i = 0; i < stream->num_bos; i++)
      drm_tegra_bo_unref(stream->bos[i]);
   free(stream->bos);
}

/* how long a job may run before it is given up on: longer than the kernel
 * lets one run before it cancels it */
#define GRATE_STREAM_JOB_TIMEOUT_MS 15000

/*
 * Release what the oldest submitted job holds once it has completed. With
 * wait, wait for it first; without, return -EAGAIN if it is still running.
 *
 * The BO cache takes a BO nobody references for idle, so a job's BOs are
 * only unreferenced once the job is known to be over. If that can't be
 * established (the wait fails, or the job outlives even the kernel's own
 * timeout), the job is dropped as it is, with its references: those BOs
 * leak instead of being handed out while the hardware may still use them.
 */
static int
grate_stream_retire(struct grate_stream *stream, bool wait)
{
   struct grate_inflight_job *oldest = &stream->inflight[0];
   int result = 0;

   if (!stream->num_inflight)
      return 0;

   if (oldest->fence) {
      result = drm_tegra_fence_wait_timeout(oldest->fence,
                                            wait ? GRATE_STREAM_JOB_TIMEOUT_MS : 0);
      if (result == -EAGAIN && !wait)
         return result; /* still running */
      if (result != 0)
         ErrorMsg("drm_tegra_fence_wait_timeout() failed %d, leaking the job and its %u BOs\n",
                  result, oldest->num_bos);
      drm_tegra_fence_free(oldest->fence);
   }

   if (result == 0) {
      /* the job's own command buffers are BOs too on the legacy UAPI */
      drm_tegra_job_free(oldest->job);
      for (unsigned i = 0; i < oldest->num_bos; i++)
         drm_tegra_bo_unref(oldest->bos[i]);
   }
   free(oldest->bos);

   stream->num_inflight--;
   memmove(&stream->inflight[0], &stream->inflight[1],
           stream->num_inflight * sizeof(stream->inflight[0]));

   return result ? -1 : 0;
}

/*
 * grate_stream_submit(stream)
 *
 * Send the pending job to the GPU without waiting for it. The job keeps its
 * BOs referenced until grate_stream_finish() or a later submission sees it
 * completed.
 */
int
grate_stream_submit(struct grate_stream *stream)
{
   struct drm_tegra_fence *fence = NULL;
   struct grate_inflight_job *slot;
   int result = 0;

   if (!stream)
      return -1;

   /* Reflushing is fine */
   if (stream->status == GRATE_STREAM_FREE)
      return 0;

   /* Return error if stream is constructed badly */
   if (stream->status != GRATE_STREAM_READY) {
      result = -1;
   } else {
      uint32_t syncobj_in = 0;

      if (stream->syncobj_out && stream->in_fence_fd >= 0) {
         if (drmSyncobjImportSyncFile(stream->drm_fd, stream->syncobj_in,
                                      stream->in_fence_fd) == 0)
            syncobj_in = stream->syncobj_in;
         else
            sync_wait(stream->in_fence_fd, -1);
         close(stream->in_fence_fd);
         stream->in_fence_fd = -1;
      }
      drm_tegra_job_set_syncobjs(stream->job, syncobj_in, stream->syncobj_out);
      result = drm_tegra_job_submit(stream->job, &fence);
      if (result != 0) {
         ErrorMsg("drm_tegra_job_submit() failed %d\n", result);
         result = -1;
         fence = NULL;
      }
   }

   /* release the jobs that are done, and make room for this one */
   while (stream->num_inflight && grate_stream_retire(stream, false) == 0)
      ;
   if (stream->num_inflight == GRATE_STREAM_MAX_INFLIGHT)
      grate_stream_retire(stream, true);

   slot = &stream->inflight[stream->num_inflight++];
   slot->job = stream->job;
   slot->fence = fence;
   slot->bos = stream->bos;
   slot->num_bos = stream->num_bos;
   slot->max_bos = stream->max_bos;

   stream->bos = NULL;
   stream->num_bos = stream->max_bos = 0;
   stream->num_draws = 0;
   stream->job = NULL;
   stream->status = GRATE_STREAM_FREE;

   return result;
}

int
grate_stream_export_fence(struct grate_stream *stream)
{
   int fd = -1;

   if (!stream->syncobj_out ||
       drmSyncobjExportSyncFile(stream->drm_fd, stream->syncobj_out, &fd))
      return -1;
   return fd;
}

void
grate_stream_wait_for(struct grate_stream *stream, int fd)
{
   if (fd >= 0)
      sync_accumulate("grate", &stream->in_fence_fd, fd);
}

void
grate_stream_wait_in_fence(struct grate_stream *stream)
{
   if (stream->in_fence_fd < 0)
      return;
   sync_wait(stream->in_fence_fd, -1);
   close(stream->in_fence_fd);
   stream->in_fence_fd = -1;
}

struct drm_tegra_fence *
grate_stream_last_fence(const struct grate_stream *stream)
{
   for (int i = (int)stream->num_inflight - 1; i >= 0; i--)
      if (stream->inflight[i].fence)
         return drm_tegra_fence_dup(stream->inflight[i].fence);
   return NULL;
}

/*
 * grate_stream_finish(stream)
 *
 * Wait for every submitted job to complete.
 */
int
grate_stream_finish(struct grate_stream *stream)
{
   int result = 0;

   while (stream->num_inflight)
      if (grate_stream_retire(stream, true))
         result = -1;

   return result;
}

/*
 * grate_stream_flush(stream)
 *
 * Submit the pending job and wait for it, and for every job before it.
 */
int
grate_stream_flush(struct grate_stream *stream)
{
   int result = grate_stream_submit(stream);

   if (stream && grate_stream_finish(stream))
      result = -1;

   return result;
}

bool
grate_stream_busy(const struct grate_stream *stream,
                  const struct drm_tegra_bo *bo)
{
   for (unsigned i = 0; i < stream->num_bos; i++)
      if (stream->bos[i] == bo)
         return true;

   for (unsigned j = 0; j < stream->num_inflight; j++)
      for (unsigned i = 0; i < stream->inflight[j].num_bos; i++)
         if (stream->inflight[j].bos[i] == bo)
            return true;

   return false;
}

/*
 * Append to the pending (ended, not yet submitted) job, or start a new one.
 */
int
grate_stream_continue(struct grate_stream *stream)
{
   if (stream && stream->status == GRATE_STREAM_READY) {
      stream->status = GRATE_STREAM_CONSTRUCT;
      return 0;
   }

   return grate_stream_begin(stream);
}

/*
 * grate_stream_begin(stream, num_words, fence, num_fences, num_syncpt_incrs,
 *          num_relocs, class_id)
 *
 * Start constructing a stream.
 *  - num_words refer to the maximum number of words the stream can contain.
 *  - fence is a pointer to a table that contains syncpoint preconditions
 *    before the stream execution can start.
 *  - num_fences indicate the number of elements in the fence table.
 *  - num_relocs indicate the number of memory references in the buffer.
 *  - class_id refers to the class_id that is selected in the beginning of a
 *    stream. If no class id is given, the default class id (=usually the
 *    client device's class) is selected.
 *
 * This function verifies that the current buffer has enough room for holding
 * the whole stream (this is computed using num_words and num_relocs). The
 * function blocks until the stream buffer is ready for use.
 */

int
grate_stream_begin(struct grate_stream *stream)
{
   int ret;

   /* check stream and its state */
   if (!(stream && stream->status == GRATE_STREAM_FREE)) {
      ErrorMsg("Stream status isn't FREE\n");
      return -1;
   }

   ret = drm_tegra_job_new(&stream->job, stream->channel);
   if (ret != 0) {
      ErrorMsg("drm_tegra_job_new() failed %d\n", ret);
      return -1;
   }

   ret = drm_tegra_pushbuf_new(&stream->buffer.pushbuf, stream->job);
   if (ret != 0) {
      ErrorMsg("drm_tegra_pushbuf_new() failed %d\n", ret);
      drm_tegra_job_free(stream->job);
      return -1;
   }

   ret = drm_tegra_pushbuf_prepare(stream->buffer.pushbuf, stream->num_words);
   if (ret != 0) {
      ErrorMsg("drm_tegra_pushbuf_prepare() failed %d\n", ret);
      drm_tegra_job_free(stream->job);
      return -1;
   }

   stream->start = stream->buffer.pushbuf->ptr;
   stream->class_id = 0;
   stream->status = GRATE_STREAM_CONSTRUCT;

   return 0;
}

/*
 * grate_stream_push_reloc(stream, h, offset)
 *
 * Push a memory reference to the stream.
 */

int
grate_stream_push_reloc(struct grate_stream *stream,
                        struct drm_tegra_bo *bo,
                        unsigned offset)
{
   int ret;

   if (!(stream && stream->status == GRATE_STREAM_CONSTRUCT)) {
      ErrorMsg("Stream status isn't CONSTRUCT\n");
      return -1;
   }

   ret = drm_tegra_pushbuf_relocate(stream->buffer.pushbuf,
                                    bo, offset, 0);
   if (ret == 0) {
      if (stream->num_bos == stream->max_bos) {
         stream->max_bos = MAX2(16, stream->max_bos * 2);
         stream->bos = realloc(stream->bos, stream->max_bos * sizeof(*stream->bos));
      }
      stream->bos[stream->num_bos++] = drm_tegra_bo_ref(bo);
   }
   if (ret != 0) {
      stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
      ErrorMsg("drm_tegra_pushbuf_relocate() failed %d\n", ret);
      return -1;
   }

   return 0;
}

/*
 * grate_stream_push(stream, word)
 *
 * Push a single word to given stream.
 */

int
grate_stream_push(struct grate_stream *stream, uint32_t word)
{
   int ret;

   if (!(stream && stream->status == GRATE_STREAM_CONSTRUCT)) {
      ErrorMsg("Stream status isn't CONSTRUCT\n");
      return -1;
   }

   ret = drm_tegra_pushbuf_prepare(stream->buffer.pushbuf, 1);
   if (ret != 0) {
      stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
      ErrorMsg("drm_tegra_pushbuf_prepare() failed %d\n", ret);
      return -1;
   }

   *stream->buffer.pushbuf->ptr++ = word;

   return 0;
}

/*
 * grate_stream_push_setclass(stream, class_id)
 *
 * Push "set class" opcode to the stream. Do nothing if the class is already
 * active
 */

int
grate_stream_push_setclass(struct grate_stream *stream, unsigned class_id)
{
   int result;

   if (stream->class_id == class_id)
      return 0;

   result = grate_stream_push(stream, host1x_opcode_setclass(class_id, 0, 0));

   if (result == 0)
      stream->class_id = class_id;

   return result;
}

/*
 * grate_stream_end(stream)
 *
 * Mark end of stream. This function pushes last syncpoint increment for
 * marking end of stream.
 */

int
grate_stream_end(struct grate_stream *stream)
{
   int ret;

   if (!(stream && stream->status == GRATE_STREAM_CONSTRUCT)) {
      ErrorMsg("Stream status isn't CONSTRUCT\n");
      return -1;
   }

   ret = drm_tegra_pushbuf_sync(stream->buffer.pushbuf,
                                DRM_TEGRA_SYNCPT_COND_OP_DONE);
   if (ret != 0) {
      stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
      ErrorMsg("drm_tegra_pushbuf_sync() failed %d\n", ret);
      return -1;
   }

   stream->status = GRATE_STREAM_READY;

   return 0;
}

/*
 * grate_reloc (variable, handle, offset)
 *
 * This function creates a reloc allocation. The function should be used in
 * conjunction with grate_stream_push_words.
 */

struct grate_reloc
grate_reloc(const void *var_ptr, struct drm_tegra_bo *bo,
            uint32_t offset, uint32_t var_offset)
{
   struct grate_reloc reloc = {var_ptr, bo, offset, var_offset};
   return reloc;
}

/*
 * grate_stream_push_words(stream, addr, words, ...)
 *
 * Push words from given address to stream. The function takes
 * reloc structs as its argument. You can generate the structs with grate_reloc
 * function.
 */

int grate_stream_push_words(struct grate_stream *stream, const void *addr,
                            unsigned words, int num_relocs, ...)
{
   struct grate_reloc reloc_arg;
   va_list ap;
   uint32_t *pushbuf_ptr;
   int ret;

   if (!(stream && stream->status == GRATE_STREAM_CONSTRUCT)) {
      ErrorMsg("Stream status isn't CONSTRUCT\n");
      return -1;
   }

   ret = drm_tegra_pushbuf_prepare(stream->buffer.pushbuf, words);
   if (ret != 0) {
      stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
      ErrorMsg("drm_tegra_pushbuf_prepare() failed %d\n", ret);
      return -1;
   }

   /* Class id should be set explicitly, for simplicity. */
   if (stream->class_id == 0) {
      stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
      ErrorMsg("HOST1X class not specified\n");
      return -1;
   }

   /* Copy the contents */
   pushbuf_ptr = stream->buffer.pushbuf->ptr;
   memcpy(pushbuf_ptr, addr, words * sizeof(uint32_t));

   /* Copy relocs */
   va_start(ap, num_relocs);
   for (; num_relocs; num_relocs--) {
      reloc_arg = va_arg(ap, struct grate_reloc);

      stream->buffer.pushbuf->ptr  = pushbuf_ptr;
      stream->buffer.pushbuf->ptr += reloc_arg.var_offset / sizeof(uint32_t);

      ret = drm_tegra_pushbuf_relocate(stream->buffer.pushbuf, reloc_arg.bo,
                                       reloc_arg.offset, 0);
      if (ret != 0) {
         stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
         ErrorMsg("drm_tegra_pushbuf_relocate() failed %d\n", ret);
         break;
      }
   }
   va_end(ap);

   stream->buffer.pushbuf->ptr = pushbuf_ptr + words;

   return ret ? -1 : 0;
}
