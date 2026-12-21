// RUN: bishengir-opt %s -optimize-simt-collectives -split-input-file | FileCheck %s
// RUN: bishengir-opt %s -optimize-simt-collectives="tile-size=0" -split-input-file | FileCheck %s --check-prefix=ZERO-TILE

// 1. Post-SIMTAutoBlockify nested TTGIR (`scf.for { scf.if { ... } }`) with
//    hoisted entry-block `#ttg.blocked` splat constants:
//    - Sub-warp masked 1D collective slice (`P = 16 -> 32`)
//    - Wide 2048-lane scan+reduction slice strip-mining (`2048 -> 256`)
//    - Cold fallback `maxsi` reduction sunk into demand-driven `scf.if`
//    - IEEE-754 bit-exact `+0.0f` zero-tile fast-skip (`i64` overflow-safe bound)
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.super-block-factor" = 16 : ui32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @two_stage_rejection_sampler_2048_nested_sbf
  // ZERO-TILE-LABEL: tt.func public @two_stage_rejection_sampler_2048_nested_sbf
  // ZERO-TILE: tensor<2048xi32, #blocked>
  // CHECK-NOT: tensor<16x
  // CHECK-NOT: tensor<2048x
  // CHECK: scf.for {{.*}} step {{.*}} : i32 {
  // CHECK:   scf.if {{.*}} {
  // CHECK:     tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked>
  // CHECK:     tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
  // CHECK:     scf.for {{.*}} iter_args({{.*}}) -> (f32, i32) : i32 {
  // CHECK:       tt.bitcast {{.*}} : tensor<256xf32, #blocked> -> tensor<256xi32, #blocked>
  // CHECK:       arith.maxui
  // CHECK:       scf.if {{.*}} -> (f32, i32) {
  // CHECK:         arith.extsi {{.*}} : i32 to i64
  // CHECK:         arith.subi {{.*}} : i64
  // CHECK:       } else {
  // CHECK:         "tt.scan"({{.*}}) <{axis = 0 : i32, reverse = false}>
  // CHECK:       }
  // CHECK:     }
  // Cold fallback `maxsi` reduction is sunk out of the hot loop into `scf.if`:
  // CHECK:     scf.if {{.*}} -> (i32) {
  // CHECK:       scf.yield
  // CHECK:     } else {
  // CHECK:       scf.for {{.*}} -> (i32) : i32 {
  // CHECK:         arith.maxsi
  // CHECK:       }
  // CHECK:     }
  // CHECK:   }
  // CHECK: }
  tt.func public @two_stage_rejection_sampler_2048_nested_sbf(
      %predicts: !tt.ptr<i32> {tt.divisibility = 16 : i32},
      %target_probs: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %draft_probs: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %metadata: !tt.ptr<i32> {tt.divisibility = 16 : i32},
      %block_sums: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %uniforms: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %num_blocks: i32) {
    %c31999 = arith.constant 31999 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %c15 = arith.constant 15 : i32
    %c16 = arith.constant 16 : i32
    %c2048 = arith.constant 2048 : i32
    %c32000 = arith.constant 32000 : i32
    %c32000_i64 = arith.constant 32000 : i64
    %f0 = arith.constant 0.000000e+00 : f32
    %z16 = arith.constant dense<0.000000e+00> : tensor<16xf32, #blocked>
    %m16 = arith.constant dense<16> : tensor<16xi32, #blocked>
    %z2048 = arith.constant dense<0.000000e+00> : tensor<2048xf32, #blocked>
    %neg1_2048 = arith.constant dense<-1> : tensor<2048xi32, #blocked>
    %vbound_2048 = arith.constant dense<32000> : tensor<2048xi32, #blocked>

    %pid = tt.get_program_id x : i32
    scf.for %sb = %pid to %num_blocks step %c16 : i32 {
      %in_grid = arith.cmpi slt, %sb, %num_blocks : i32
      scf.if %in_grid {
        %req = arith.addi %sb, %c0 : i32
        %moff = arith.muli %req, %c3 : i32
        %mptr0 = tt.addptr %metadata, %moff : !tt.ptr<i32>, i32
        %trow32 = tt.load %mptr0 : !tt.ptr<i32>
        %trow = arith.extsi %trow32 : i32 to i64
        %mptr1 = tt.addptr %mptr0, %c1 : !tt.ptr<i32>, i32
        %out32 = tt.load %mptr1 : !tt.ptr<i32>
        %out_idx = arith.extsi %out32 : i32 to i64
        %mptr2 = tt.addptr %mptr0, %c2 : !tt.ptr<i32>, i32
        %acc = tt.load %mptr2 : !tt.ptr<i32>

        %boffs = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
        %bmask = arith.cmpi slt, %boffs, %m16 : tensor<16xi32, #blocked>
        %brow = arith.muli %req, %c16 : i32
        %bbase = tt.addptr %block_sums, %brow : !tt.ptr<f32>, i32
        %bsplat = tt.splat %bbase : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #blocked>
        %bptrs = tt.addptr %bsplat, %boffs : tensor<16x!tt.ptr<f32>, #blocked>, tensor<16xi32, #blocked>
        %sums = tt.load %bptrs, %bmask, %z16 : tensor<16x!tt.ptr<f32>, #blocked>
        %bcdf = "tt.scan"(%sums) <{axis = 0 : i32, reverse = false}> ({
        ^bb0(%a: f32, %b: f32):
          %s = arith.addf %a, %b : f32
          tt.scan.return %s : f32
        }) : (tensor<16xf32, #blocked>) -> tensor<16xf32, #blocked>
        %tot = "tt.reduce"(%sums) <{axis = 0 : i32}> ({
        ^bb0(%a: f32, %b: f32):
          %s = arith.addf %a, %b : f32
          tt.reduce.return %s : f32
        }) : (tensor<16xf32, #blocked>) -> f32
        %uptr = tt.addptr %uniforms, %req : !tt.ptr<f32>, i32
        %coin = tt.load %uptr : !tt.ptr<f32>
        %tval = arith.mulf %coin, %tot : f32
        %tvsplat = tt.splat %tval : f32 -> tensor<16xf32, #blocked>
        %ble = arith.cmpf ole, %bcdf, %tvsplat : tensor<16xf32, #blocked>
        %band = arith.andi %ble, %bmask : tensor<16xi1, #blocked>
        %bext = arith.extui %band : tensor<16xi1, #blocked> to tensor<16xi32, #blocked>
        %bcnt = "tt.reduce"(%bext) <{axis = 0 : i32}> ({
        ^bb0(%a: i32, %b: i32):
          %s = arith.addi %a, %b : i32
          tt.reduce.return %s : i32
        }) : (tensor<16xi32, #blocked>) -> i32
        %selb = arith.minsi %bcnt, %c15 : i32
        %sbsplat = tt.splat %selb : i32 -> tensor<16xi32, #blocked>
        %pmask = arith.cmpi slt, %boffs, %sbsplat : tensor<16xi32, #blocked>
        %pvals = arith.select %pmask, %sums, %z16 : tensor<16xi1, #blocked>, tensor<16xf32, #blocked>
        %psum = "tt.reduce"(%pvals) <{axis = 0 : i32}> ({
        ^bb0(%a: f32, %b: f32):
          %s = arith.addf %a, %b : f32
          tt.reduce.return %s : f32
        }) : (tensor<16xf32, #blocked>) -> f32
        %lsub = arith.subf %tval, %psum : f32
        %ltgt = arith.maxnumf %lsub, %f0 : f32

        %loffs = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
        %vbase = arith.muli %selb, %c2048 : i32
        %vbsplat = tt.splat %vbase : i32 -> tensor<2048xi32, #blocked>
        %voffs = arith.addi %vbsplat, %loffs : tensor<2048xi32, #blocked>
        %vmask = arith.cmpi slt, %voffs, %vbound_2048 : tensor<2048xi32, #blocked>
        %roff = arith.muli %trow, %c32000_i64 : i64
        %tbase = tt.addptr %target_probs, %roff : !tt.ptr<f32>, i64
        %tsplat = tt.splat %tbase : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>, #blocked>
        %tptrs = tt.addptr %tsplat, %voffs : tensor<2048x!tt.ptr<f32>, #blocked>, tensor<2048xi32, #blocked>
        %tprobs = tt.load %tptrs, %vmask, %z2048 : tensor<2048x!tt.ptr<f32>, #blocked>
        %is_acc = arith.cmpi eq, %acc, %c1 : i32
        %res = scf.if %is_acc -> (tensor<2048xf32, #blocked>) {
          scf.yield %tprobs : tensor<2048xf32, #blocked>
        } else {
          %dbase = tt.addptr %draft_probs, %roff : !tt.ptr<f32>, i64
          %dsplat = tt.splat %dbase : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>, #blocked>
          %dptrs = tt.addptr %dsplat, %voffs : tensor<2048x!tt.ptr<f32>, #blocked>, tensor<2048xi32, #blocked>
          %dprobs = tt.load %dptrs, %vmask, %z2048 : tensor<2048x!tt.ptr<f32>, #blocked>
          %diff = arith.subf %tprobs, %dprobs : tensor<2048xf32, #blocked>
          %clamped = arith.maxnumf %diff, %z2048 : tensor<2048xf32, #blocked>
          scf.yield %clamped : tensor<2048xf32, #blocked>
        }
        %lcdf = "tt.scan"(%res) <{axis = 0 : i32, reverse = false}> ({
        ^bb0(%a: f32, %b: f32):
          %s = arith.addf %a, %b : f32
          tt.scan.return %s : f32
        }) : (tensor<2048xf32, #blocked>) -> tensor<2048xf32, #blocked>
        %ltsplat = tt.splat %ltgt : f32 -> tensor<2048xf32, #blocked>
        %lle = arith.cmpf ole, %lcdf, %ltsplat : tensor<2048xf32, #blocked>
        %land = arith.andi %lle, %vmask : tensor<2048xi1, #blocked>
        %lext = arith.extui %land : tensor<2048xi1, #blocked> to tensor<2048xi32, #blocked>
        %lidx = "tt.reduce"(%lext) <{axis = 0 : i32}> ({
        ^bb0(%a: i32, %b: i32):
          %s = arith.addi %a, %b : i32
          tt.reduce.return %s : i32
        }) : (tensor<2048xi32, #blocked>) -> i32
        %pos = arith.cmpf ogt, %res, %z2048 : tensor<2048xf32, #blocked>
        %posm = arith.andi %pos, %vmask : tensor<2048xi1, #blocked>
        %lsel = arith.select %posm, %loffs, %neg1_2048 : tensor<2048xi1, #blocked>, tensor<2048xi32, #blocked>
        %last = "tt.reduce"(%lsel) <{axis = 0 : i32}> ({
        ^bb0(%a: i32, %b: i32):
          %m = arith.maxsi %a, %b : i32
          tt.reduce.return %m : i32
        }) : (tensor<2048xi32, #blocked>) -> i32
        %rem = arith.subi %c32000, %vbase : i32
        %vcnt = arith.minsi %rem, %c2048 : i32
        %in_rng = arith.cmpi slt, %lidx, %vcnt : i32
        %picked = arith.select %in_rng, %lidx, %last : i32
        %nonneg = arith.cmpi sge, %picked, %c0 : i32
        %tok_raw = arith.addi %vbase, %picked : i32
        %tok = arith.select %nonneg, %tok_raw, %c31999 : i32
        %tok_clamped = arith.minsi %tok, %c31999 : i32
        %optr = tt.addptr %predicts, %out_idx : !tt.ptr<i32>, i64
        tt.store %optr, %tok_clamped : !tt.ptr<i32>
      }
    }
    tt.return
  }
}

// -----

// 2. CSE-shared `tt.make_range(0, 2048)` (`PNB == VBS == 2048`) strip-mines all
//    4 hot phases to `tensor<256x..., #blocked>` and cold-sinks Stage-2 `%last`.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @cse_shared_2048_multi_phase_sampler
  // CHECK-NOT: tensor<2048x
  // CHECK: scf.for {{.*}} -> (f32) : i32
  // CHECK: scf.for {{.*}} -> (f32, i32) : i32
  // CHECK: scf.for {{.*}} -> (f32) : i32
  // CHECK: scf.for {{.*}} -> (f32, i32) : i32
  // CHECK: scf.if {{.*}} -> (i32)
  tt.func public @cse_shared_2048_multi_phase_sampler(
      %predicts: !tt.ptr<i32> {tt.divisibility = 16 : i32},
      %target_probs: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %block_sums: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %uniforms: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c0 = arith.constant 0 : i32
    %c76 = arith.constant 76 : i32
    %c77 = arith.constant 77 : i32
    %c2048 = arith.constant 2048 : i32
    %c157183 = arith.constant 157183 : i32
    %c157184 = arith.constant 157184 : i32
    %f0 = arith.constant 0.000000e+00 : f32
    %z2048 = arith.constant dense<0.000000e+00> : tensor<2048xf32, #blocked>
    %m2048 = arith.constant dense<77> : tensor<2048xi32, #blocked>
    %neg1_2048 = arith.constant dense<-1> : tensor<2048xi32, #blocked>
    %vbound_2048 = arith.constant dense<157184> : tensor<2048xi32, #blocked>

    %req = tt.get_program_id x : i32
    %boffs = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
    %bmask = arith.cmpi slt, %boffs, %m2048 : tensor<2048xi32, #blocked>
    %brow = arith.muli %req, %c77 : i32
    %bbase = tt.addptr %block_sums, %brow : !tt.ptr<f32>, i32
    %bsplat = tt.splat %bbase : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>, #blocked>
    %bptrs = tt.addptr %bsplat, %boffs : tensor<2048x!tt.ptr<f32>, #blocked>, tensor<2048xi32, #blocked>
    %sums = tt.load %bptrs, %bmask, %z2048 : tensor<2048x!tt.ptr<f32>, #blocked>
    %bcdf = "tt.scan"(%sums) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.scan.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> tensor<2048xf32, #blocked>
    %tot = "tt.reduce"(%sums) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> f32
    %uptr = tt.addptr %uniforms, %req : !tt.ptr<f32>, i32
    %coin = tt.load %uptr : !tt.ptr<f32>
    %tval = arith.mulf %coin, %tot : f32
    %tvsplat = tt.splat %tval : f32 -> tensor<2048xf32, #blocked>
    %ble = arith.cmpf ole, %bcdf, %tvsplat : tensor<2048xf32, #blocked>
    %band = arith.andi %ble, %bmask : tensor<2048xi1, #blocked>
    %bext = arith.extui %band : tensor<2048xi1, #blocked> to tensor<2048xi32, #blocked>
    %bcnt = "tt.reduce"(%bext) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2048xi32, #blocked>) -> i32
    %selb = arith.minsi %bcnt, %c76 : i32
    %sbsplat = tt.splat %selb : i32 -> tensor<2048xi32, #blocked>
    %pmask = arith.cmpi slt, %boffs, %sbsplat : tensor<2048xi32, #blocked>
    %pvals = arith.select %pmask, %sums, %z2048 : tensor<2048xi1, #blocked>, tensor<2048xf32, #blocked>
    %psum = "tt.reduce"(%pvals) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> f32
    %lsub = arith.subf %tval, %psum : f32
    %ltgt = arith.maxnumf %lsub, %f0 : f32

    %vbase = arith.muli %selb, %c2048 : i32
    %vbsplat = tt.splat %vbase : i32 -> tensor<2048xi32, #blocked>
    %voffs = arith.addi %vbsplat, %boffs : tensor<2048xi32, #blocked>
    %vmask = arith.cmpi slt, %voffs, %vbound_2048 : tensor<2048xi32, #blocked>
    %roff = arith.muli %req, %c157184 : i32
    %tbase = tt.addptr %target_probs, %roff : !tt.ptr<f32>, i32
    %tsplat = tt.splat %tbase : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>, #blocked>
    %tptrs = tt.addptr %tsplat, %voffs : tensor<2048x!tt.ptr<f32>, #blocked>, tensor<2048xi32, #blocked>
    %res = tt.load %tptrs, %vmask, %z2048 : tensor<2048x!tt.ptr<f32>, #blocked>
    %lcdf = "tt.scan"(%res) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.scan.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> tensor<2048xf32, #blocked>
    %ltsplat = tt.splat %ltgt : f32 -> tensor<2048xf32, #blocked>
    %lle = arith.cmpf ole, %lcdf, %ltsplat : tensor<2048xf32, #blocked>
    %land = arith.andi %lle, %vmask : tensor<2048xi1, #blocked>
    %lext = arith.extui %land : tensor<2048xi1, #blocked> to tensor<2048xi32, #blocked>
    %lidx = "tt.reduce"(%lext) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2048xi32, #blocked>) -> i32
    %pos = arith.cmpf ogt, %res, %z2048 : tensor<2048xf32, #blocked>
    %posm = arith.andi %pos, %vmask : tensor<2048xi1, #blocked>
    %lsel = arith.select %posm, %boffs, %neg1_2048 : tensor<2048xi1, #blocked>, tensor<2048xi32, #blocked>
    %last = "tt.reduce"(%lsel) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %m = arith.maxsi %a, %b : i32
      tt.reduce.return %m : i32
    }) : (tensor<2048xi32, #blocked>) -> i32
    %rem = arith.subi %c157184, %vbase : i32
    %vcnt = arith.minsi %rem, %c2048 : i32
    %in_rng = arith.cmpi slt, %lidx, %vcnt : i32
    %picked = arith.select %in_rng, %lidx, %last : i32
    %nonneg = arith.cmpi sge, %picked, %c0 : i32
    %tok_raw = arith.addi %vbase, %picked : i32
    %tok = arith.select %nonneg, %tok_raw, %c157183 : i32
    %optr = tt.addptr %predicts, %req : !tt.ptr<i32>, i32
    tt.store %optr, %tok : !tt.ptr<i32>
    tt.return
  }
}

// -----

// 3. `N = 1024` closed single-warp 1D scan+reduce (`32` elems/lane -> `8`
//    elems/lane) is strip-mined into 4 tiles of `tensor<256x..., #blocked>`.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @closed_1024_single_warp_tiled
  // CHECK-NOT: tensor<1024x
  // CHECK: tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
  // CHECK: scf.for {{.*}} -> (f32, f32) : i32
  tt.func public @closed_1024_single_warp_tiled(
      %in: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %in_splat = tt.splat %in : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %in_ptrs = tt.addptr %in_splat, %offs : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %vals = tt.load %in_ptrs : tensor<1024x!tt.ptr<f32>, #blocked>
    %cdf = "tt.scan"(%vals) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.scan.return %s : f32
    }) : (tensor<1024xf32, #blocked>) -> tensor<1024xf32, #blocked>
    %tot = "tt.reduce"(%cdf) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<1024xf32, #blocked>) -> f32
    tt.store %out, %tot : !tt.ptr<f32>
    tt.return
  }
}

// -----

// 4. Negative test: multi-warp TTGIR (`ttg.num-warps = 4`) is strictly honored
//    and left untouched so multi-warp UB barriers are not multiplied by tiling.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @multi_warp_4_directive_honored_untouched
  // CHECK: tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
  // CHECK-NOT: scf.for
  tt.func public @multi_warp_4_directive_honored_untouched(
      %in: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %offs = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
    %in_splat = tt.splat %in : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>, #blocked>
    %in_ptrs = tt.addptr %in_splat, %offs : tensor<2048x!tt.ptr<f32>, #blocked>, tensor<2048xi32, #blocked>
    %vals = tt.load %in_ptrs : tensor<2048x!tt.ptr<f32>, #blocked>
    %cdf = "tt.scan"(%vals) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.scan.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> tensor<2048xf32, #blocked>
    %tot = "tt.reduce"(%cdf) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> f32
    tt.store %out, %tot : !tt.ptr<f32>
    tt.return
  }
}

// -----

// 5. Negative test: full `tt.scan` tensor stored to memory must NOT be tiled.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @escaping_scan_store_untouched
  // CHECK: tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
  // CHECK-NOT: scf.for
  // CHECK: tt.store {{.*}} : tensor<2048x!tt.ptr<f32>, #blocked>
  tt.func public @escaping_scan_store_untouched(
      %in: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %out: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %sum_out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %offs = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
    %in_splat = tt.splat %in : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>, #blocked>
    %in_ptrs = tt.addptr %in_splat, %offs : tensor<2048x!tt.ptr<f32>, #blocked>, tensor<2048xi32, #blocked>
    %vals = tt.load %in_ptrs : tensor<2048x!tt.ptr<f32>, #blocked>
    %cdf = "tt.scan"(%vals) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.scan.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> tensor<2048xf32, #blocked>
    %tot = "tt.reduce"(%cdf) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> f32
    %out_splat = tt.splat %out : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>, #blocked>
    %out_ptrs = tt.addptr %out_splat, %offs : tensor<2048x!tt.ptr<f32>, #blocked>, tensor<2048xi32, #blocked>
    tt.store %out_ptrs, %cdf : tensor<2048x!tt.ptr<f32>, #blocked>
    tt.store %sum_out, %tot : !tt.ptr<f32>
    tt.return
  }
}

// -----

// 6. Negative test: narrow `N = 512` (`16` elems/lane) closed 1D scan+reduce
//    is left unrolled under default `minExtent = 1024`.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @narrow_512_dense_scan_reduce_untouched
  // CHECK: tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
  // CHECK-NOT: scf.for
  tt.func public @narrow_512_dense_scan_reduce_untouched(
      %in: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %offs = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %in_splat = tt.splat %in : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %in_ptrs = tt.addptr %in_splat, %offs : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %vals = tt.load %in_ptrs : tensor<512x!tt.ptr<f32>, #blocked>
    %cdf = "tt.scan"(%vals) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.scan.return %s : f32
    }) : (tensor<512xf32, #blocked>) -> tensor<512xf32, #blocked>
    %tot = "tt.reduce"(%cdf) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<512xf32, #blocked>) -> f32
    tt.store %out, %tot : !tt.ptr<f32>
    tt.return
  }
}

// -----

// 7. Negative test: unmasked sub-warp `P = 16` `tt.load` is NOT widened to 32
//    lanes (would read 16 out-of-bounds elements), while the accompanying
//    `N = 2048` closed slice IS strip-mined to 256.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @unmasked_subwarp_not_widened_but_2048_tiled
  // CHECK: tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
  // CHECK-NOT: tensor<32xi32, #blocked>
  // CHECK-NOT: tensor<2048x
  // CHECK: tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
  // CHECK: scf.for
  tt.func public @unmasked_subwarp_not_widened_but_2048_tiled(
      %p16: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %p2048: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %r16 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
    %s16 = tt.splat %p16 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #blocked>
    %a16 = tt.addptr %s16, %r16 : tensor<16x!tt.ptr<f32>, #blocked>, tensor<16xi32, #blocked>
    %v16 = tt.load %a16 : tensor<16x!tt.ptr<f32>, #blocked>
    %sum16 = "tt.reduce"(%v16) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<16xf32, #blocked>) -> f32

    %r2048 = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
    %s2048 = tt.splat %p2048 : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>, #blocked>
    %a2048 = tt.addptr %s2048, %r2048 : tensor<2048x!tt.ptr<f32>, #blocked>, tensor<2048xi32, #blocked>
    %v2048 = tt.load %a2048 : tensor<2048x!tt.ptr<f32>, #blocked>
    %cdf = "tt.scan"(%v2048) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.scan.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> tensor<2048xf32, #blocked>
    %sum2048 = "tt.reduce"(%cdf) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> f32
    %res = arith.addf %sum16, %sum2048 : f32
    tt.store %out, %res : !tt.ptr<f32>
    tt.return
  }
}

// -----

// 8. Negative test: interleaved `tt.store` inside `[firstSliceIdx, lastSliceIdx]`
//    must NOT be reordered across slice `tt.load`s.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @interleaved_store_hazard_untouched
  // CHECK-NOT: scf.for
  tt.func public @interleaved_store_hazard_untouched(
      %in: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %f1 = arith.constant 1.000000e+00 : f32
    %offs = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
    %in_splat = tt.splat %in : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>, #blocked>
    %in_ptrs = tt.addptr %in_splat, %offs : tensor<2048x!tt.ptr<f32>, #blocked>, tensor<2048xi32, #blocked>
    %vals = tt.load %in_ptrs : tensor<2048x!tt.ptr<f32>, #blocked>
    tt.store %in, %f1 : !tt.ptr<f32>
    %cdf = "tt.scan"(%vals) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.scan.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> tensor<2048xf32, #blocked>
    %tot = "tt.reduce"(%cdf) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<2048xf32, #blocked>) -> f32
    tt.store %out, %tot : !tt.ptr<f32>
    tt.return
  }
}
