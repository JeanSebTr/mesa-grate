#ifndef GRATE_PROGRAM_H
#define GRATE_PROGRAM_H

#include "pipe/p_context.h"
#include "pipe/p_state.h"

#include "grate_compiler.h"

struct grate_shader_blob {
   uint32_t *commands;
   int num_commands;
};

struct grate_vertex_shader_state {
   struct pipe_shader_state base;
   struct grate_shader_blob blob;
   uint16_t output_mask;
   uint16_t output_semantic[16];
   int num_consts;
   uint32_t immediates[32][4];
   int num_immediates;
};

/*
 * What one blend mode's compile produced: one program per pass (see
 * fp/nir.c) and what the draw code needs to run each. Blending takes room
 * in the last pass, so two modes of one shader can be different programs,
 * with different passes, uniform tables, linking and spill slots.
 */
struct grate_fs_variant {
   int num_segments;
   struct grate_fs_pass {
      struct grate_shader_blob blob;
      struct grate_fp_info info;
   } pass[];
};

struct grate_fragment_shader_state {
   struct pipe_shader_state base;
   /* allocated when the mode is first drawn with (unblended: at creation) */
   struct grate_fs_variant *variants[GRATE_BLEND_COUNT];
   struct nir_shader *nir;
};

struct grate_context;

/* the bound fragment shader's programs for the bound blend state */
const struct grate_fs_variant *
grate_fs_variant(struct grate_context *context);

void
grate_context_program_init(struct pipe_context *pcontext);

#endif
