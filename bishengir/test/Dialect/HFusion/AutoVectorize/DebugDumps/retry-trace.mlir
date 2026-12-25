// REQUIRES: asserts
// RUN: bishengir-opt %S/../auto-vectorize-v2-mcf-retry-on-vectorize-failure.mlir \
// RUN:   -hfusion-auto-vectorize-v2="enable-multiple-consumer-fusion=true" \
// RUN:   -debug-only=av2-fusion-debug \
// RUN:   -o /dev/null 2>&1 | FileCheck %s --strict-whitespace --implicit-check-not="Attempt #"
// RUN: not bishengir-opt %s -hfusion-auto-vectorize-v2="enable-multiple-consumer-fusion=false" \
// RUN:   -debug-only=av2-fusion-debug -o /dev/null 2>&1 | FileCheck %s --check-prefix=VERIFY

// CHECK:       {{^}}Labeled IR:
// CHECK-LABEL: {{^}}AV2 plan for @softmax_mcf_retry (attempt 1, MCF=on)
// CHECK:       {{^}}  Try to fuse Op=#2 as a sibling
// CHECK:       {{^}}    Search for an eligible group:
// CHECK:       {{^}}      No eligible group found
// CHECK:       {{^}}    Planned: create a new group for Op=#2
// CHECK:       {{^}}  Try to fuse Op=#3 as a sibling
// CHECK:       {{^}}    Search for an eligible group:
// CHECK:       {{^}}      Group=[#2] rejected. Reason: Incompatible shapes
// CHECK:       {{^}}        Candidate shape: [16384], group leaf shape: [1,16384]
// CHECK:       {{^}}      No eligible group found
// CHECK:       {{^}}    Planned: create a new group for Op=#3
// CHECK:       {{^}}  Try to fuse Op=#1 as a producer through consumer Op=#2
// CHECK:       {{^}}    Search for an eligible consumer group:
// CHECK-NEXT:  {{^}}      Group=[#3] rejected. Reason: Incompatible shapes
// CHECK-NEXT:  {{^}}        Candidate shape: [1,16384], group leaf shape: [16384]
// CHECK-NEXT:  {{^}}      Group=[#2] is eligible
// CHECK-NEXT:  {{^}}    Selected Group=[#2]
// CHECK:       {{^}}    Validate the selected group:
// CHECK:       {{^}}    Planned: add Op=#1 to Group=[#2] as a producer
// CHECK:       {{^}}Final plan{{$}}
// CHECK:       {{^}}  Group=[#1,#2] Loop=outlined-loop-target-1
// CHECK:       {{^}}    Op=#1 Role=producer Shape=[1,16384] TileSize=[1,64]
// CHECK:       {{^}}    Op=#2 Role=leaf Shape=[1,16384] TileSize=[1,64]
// CHECK:       {{^}}  Group=[#3] Loop=outlined-loop-target-2
// CHECK:       {{^}}    Op=#3 Role=leaf Shape=[16384] TileSize=[64]
// CHECK:       {{^}}Attempt #1 discarded. Reason: Transform application failed{{$}}

// CHECK:       {{^}}Labeled IR:
// CHECK-LABEL: {{^}}AV2 plan for @softmax_mcf_retry (attempt 2, MCF=off)
// CHECK:       {{^}}  Try to fuse Op=#2 as a sibling
// CHECK:       {{^}}    Search for an eligible group:
// CHECK:       {{^}}      No eligible group found
// CHECK:       {{^}}    Planned: create a new group for Op=#2
// CHECK:       {{^}}  Try to fuse Op=#3 as a sibling
// CHECK:       {{^}}    Search for an eligible group:
// CHECK:       {{^}}      Group=[#2] rejected. Reason: Incompatible shapes
// CHECK:       {{^}}        Candidate shape: [16384], group leaf shape: [1,16384]
// CHECK:       {{^}}      No eligible group found
// CHECK:       {{^}}    Planned: create a new group for Op=#3
// CHECK:       {{^}}  Try to fuse Op=#1 as a producer through consumer Op=#2
// CHECK:       {{^}}    Producer fusion rejected. Reason: The producer's users do not all share a fusion group
// CHECK:       {{^}}    No producer fusion target
// CHECK:       {{^}}    Fallback to sibling fusion for Op=#1
// CHECK:       {{^}}      Search for an eligible group:
// CHECK:       {{^}}        Group=[#2] rejected. Reason: Data dependency between the candidate and Op=#2
// CHECK:       {{^}}        Group=[#3] rejected. Reason: Incompatible shapes
// CHECK:       {{^}}          Candidate shape: [1,16384], group leaf shape: [16384]
// CHECK:       {{^}}        No eligible group found
// CHECK:       {{^}}      Planned: create a new group for Op=#1
// CHECK:       {{^}}Final plan{{$}}
// CHECK:       {{^}}  Group=[#1] Loop=outlined-loop-target-3
// CHECK:       {{^}}    Op=#1 Role=leaf Shape=[1,16384] TileSize=[1,64]
// CHECK:       {{^}}  Group=[#2] Loop=outlined-loop-target-1
// CHECK:       {{^}}    Op=#2 Role=leaf Shape=[1,16384] TileSize=[1,64]
// CHECK:       {{^}}  Group=[#3] Loop=outlined-loop-target-2
// CHECK:       {{^}}    Op=#3 Role=leaf Shape=[16384] TileSize=[64]
// CHECK:       {{^}}Attempt #2 committed{{$}}

// VERIFY: unexpected vector operation outside outlined vector region
// VERIFY: Attempt #1 discarded. Reason: Vector region verification failed{{$}}
func.func @free_vector(%x: f32) -> vector<4xf32>
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = vector.broadcast %x : f32 to vector<4xf32>
  return %0 : vector<4xf32>
}
