/*
 * Copyright © 2012, 2013 Thierry Reding
 * Copyright © 2013 Erik Faye-Lund
 * Copyright © 2014 NVIDIA Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE COPYRIGHT HOLDER(S) OR AUTHOR(S) BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

#include <errno.h>
#include <string.h>

#include <xf86drm.h>

#include "uapi_v1.h"

static int drm_tegra_channel_setup(struct drm_tegra_channel *channel)
{
	struct drm_tegra *drm = channel->drm;
	struct drm_tegra_get_syncpt args;
	int err;

	memset(&args, 0, sizeof(args));
	args.context = channel->context;
	args.index = 0;

	err = drmCommandWriteRead(drm->fd, DRM_TEGRA_GET_SYNCPT, &args,
				  sizeof(args));
	if (err < 0)
		return err;

	channel->syncpt = args.id;

	return 0;
}

/*
 * The channel UAPI: a channel context on the engine. Its jobs need a
 * syncpoint, see drm_tegra_channel_syncpt(). Fails with -ENOTTY (or -EINVAL
 * on older kernels) when the kernel doesn't offer it.
 */
static int drm_tegra_channel_open_uapi(struct drm_tegra_channel *channel)
{
	struct drm_tegra *drm = channel->drm;
	struct drm_tegra_channel_open open_args;
	int err;

	memset(&open_args, 0, sizeof(open_args));
	open_args.host1x_class = channel->class;

	err = drm_tegra_ioctl(drm->fd, DRM_IOCTL_TEGRA_CHANNEL_OPEN, &open_args);
	if (err < 0)
		return err;

	channel->context = open_args.context;
	channel->channel_uapi = true;

	simple_mtx_lock(&drm->channel_lock);
	channel->serial = ++drm->channel_serial;
	list_addtail(&channel->link, &drm->channels);
	simple_mtx_unlock(&drm->channel_lock);

	return 0;
}

/*
 * The syncpoint of the channel's jobs. With the channel UAPI syncpoints are
 * ours to allocate, and scarce: Tegra20 has 32 for the whole system, devices
 * included. So a channel only takes one when its first job is created, and
 * the 2D channels of a screen share one.
 *
 * Sharing keeps fences in order: the kernel gives a job its syncpoint value
 * and queues it in one step, per engine. But when a job times out, the
 * kernel locks its syncpoint and cancels the jobs queued on it, so sharing
 * widens a hang to every channel that shares: fine for 2D's fills and
 * copies, not for 3D, where a channel keeps a syncpoint of its own.
 */
int drm_tegra_channel_syncpt(struct drm_tegra_channel *channel, uint32_t *id)
{
	struct drm_tegra *drm = channel->drm;
	bool shared = channel->class == HOST1X_CLASS_GR2D;
	struct drm_tegra_syncpoint_allocate args;
	int err = 0;

	if (!channel->channel_uapi || channel->syncpt) {
		*id = channel->syncpt;
		return 0;
	}

	simple_mtx_lock(&drm->channel_lock);
	if (!shared || !drm->syncpt_2d_users) {
		memset(&args, 0, sizeof(args));
		err = drm_tegra_ioctl(drm->fd,
				      DRM_IOCTL_TEGRA_SYNCPOINT_ALLOCATE, &args);
		if (err == 0 && shared)
			drm->syncpt_2d = args.id;
		else if (err == 0)
			channel->syncpt = args.id;
	}
	if (err == 0 && shared) {
		drm->syncpt_2d_users++;
		channel->syncpt = drm->syncpt_2d;
	}
	simple_mtx_unlock(&drm->channel_lock);

	*id = channel->syncpt;
	return err;
}

int drm_tegra_channel_open(struct drm_tegra_channel **channelp,
			   struct drm_tegra *drm,
			   enum drm_tegra_class client)
{
	struct drm_tegra_open_channel args;
	struct drm_tegra_channel *channel;
	enum host1x_class class;
	int err;

	if (!channelp || !drm)
		return -EINVAL;

	switch (client) {
	case DRM_TEGRA_GR2D:
		class = HOST1X_CLASS_GR2D;
		break;

	case DRM_TEGRA_GR3D:
		class = HOST1X_CLASS_GR3D;
		break;

	default:
		return -EINVAL;
	}

	channel = calloc(1, sizeof(*channel));
	if (!channel)
		return -ENOMEM;

	channel->drm = drm;
	channel->class = class;

	if (drm->uapi != DRM_TEGRA_UAPI_LEGACY) {
		err = drm_tegra_channel_open_uapi(channel);
		if (err == 0) {
			drm->uapi = DRM_TEGRA_UAPI_CHANNEL;
			*channelp = channel;
			return 0;
		}
		if (drm->uapi == DRM_TEGRA_UAPI_CHANNEL ||
		    (err != -ENOTTY && err != -EINVAL)) {
			free(channel);
			return err;
		}
		drm->uapi = DRM_TEGRA_UAPI_LEGACY;
	}

	memset(&args, 0, sizeof(args));
	args.client = class;

	err = drmCommandWriteRead(drm->fd, DRM_TEGRA_OPEN_CHANNEL, &args,
				  sizeof(args));
	if (err < 0) {
		free(channel);
		return err;
	}

	channel->context = args.context;
	channel->class = class;

	err = drm_tegra_channel_setup(channel);
	if (err < 0) {
		free(channel);
		return err;
	}

	*channelp = channel;

	return 0;
}

int drm_tegra_channel_close(struct drm_tegra_channel *channel)
{
	struct drm_tegra_close_channel args;
	struct drm_tegra *drm;
	int err;

	if (!channel)
		return -EINVAL;

	drm = channel->drm;

	if (channel->channel_uapi) {
		struct drm_tegra_channel_close close_args;
		struct drm_tegra_syncpoint_free sp_args;

		/* its BO mappings go with the context */
		simple_mtx_lock(&drm->channel_lock);
		list_del(&channel->link);
		/* the shared 2D syncpoint goes with its last user */
		if (channel->syncpt && channel->class == HOST1X_CLASS_GR2D &&
		    --drm->syncpt_2d_users)
			channel->syncpt = 0;
		simple_mtx_unlock(&drm->channel_lock);

		memset(&close_args, 0, sizeof(close_args));
		close_args.context = channel->context;
		err = drm_tegra_ioctl(drm->fd, DRM_IOCTL_TEGRA_CHANNEL_CLOSE, &close_args);

		if (channel->syncpt) {
			memset(&sp_args, 0, sizeof(sp_args));
			sp_args.id = channel->syncpt;
			drm_tegra_ioctl(drm->fd, DRM_IOCTL_TEGRA_SYNCPOINT_FREE, &sp_args);
		}

		free(channel);
		return err;
	}

	memset(&args, 0, sizeof(args));
	args.context = channel->context;

	err = drmCommandWriteRead(drm->fd, DRM_TEGRA_CLOSE_CHANNEL, &args,
				  sizeof(args));
	if (err < 0)
		return err;

	free(channel);

	return 0;
}
