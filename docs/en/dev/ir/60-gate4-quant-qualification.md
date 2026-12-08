# Gate 4 quantization qualification

This records Tile-path evidence and outstanding Buffer ownership work. The
181-test baseline reported for this integration included the dequant, quant MX,
quant, verifier and staged-transport suites, using PTOAS v0.80. It is not a
byte-conflict or Buffer ownership measurement.

| Target | Family and native variant | Tile evidence | Buffer ownership |
| --- | --- | --- | --- |
| A2/A3 | INT8/INT16 row dequant, row-major input; row/column-major FP32 coefficients | Target support predicate admits Tile calls; existing dequant codegen tests cover emission and coefficient views | Not implemented: physical input and coefficient effects, backing bounds, and lowering |
| A5 | INT8/INT16 row dequant, 64-lane reads | Tile predicate checks final vector against the physical tile shape; existing tests cover rejection and PTO emission | Tile qualification includes an offset backing and an independent conflict oracle; Buffer still needs operand effects and lowering, and A5 local ownership requires Gate 5 |
| A5 | MX raw, axis 0, FP16/BF16/FP32; FP8 and supported FP4 | Tile type inference uses grouped rows times physical source pitch for scratch capacity; existing codegen tests exercise axis 0 | Not implemented: source pitch, exact output writes, scratch effects and selected workspace bounds |
| A5 | MX raw, axis 1, FP16/BF16/FP32; FP8 and supported FP4 | Tile type inference uses group count; the noncanonical FP32 unrolled form requires twice that capacity for scaling and one group count for max | Tile controls exercise capacity, a possible write observed in the suffix, and independent neighbors; Buffer still needs may-write and definite-write effects, lowering, and Gate 5 |
| A2/A3 | MX | No target qualification established here | Unimplemented: establish upstream target capability and native variant before admission |

The direct predicate tests cover the 32-column dequant row with and without a spare backing row and exact and one-short MX workspace capacity. Three DSL tests cover an accepted offset view, an overhanging dequant view, and an undersized or overhanging MX workspace. Buffer admission still requires a native operand contract, a lowering, and conservative effects for any unknown write. A5 endpoint ownership additionally requires Gate 5.

Two additional native controls passed with PTOAS v0.80 (2 tests, 0.23 seconds).
The dequant program writes one byte in the padded part of a 64-lane read from
an offset source view and writes an independently allocated neighbor. Its byte
oracle derives the addresses from emitted allocations: the first writer overlaps
the physical read outside its 32-byte logical row; the neighbor and separately
allocated scale and offset reads are disjoint.
The MX program initializes a 192-element backing, passes its offset 128-element
view as FP32 axis1 scaling scratch, and reads the last element of that view
after quantization. Its oracle places the observer inside the scratch capacity
and a neighboring byte range outside it. Both programs reach native TDEQUANT or
TQUANT emission, and both retain a Buffer-selection refusal and an AutoSync
fallback on the same DSL program.

The MX scratch descriptor's 64 valid elements do not prove which of its 128
allocated elements native code overwrites. The observer is therefore a possible
conflict within the enclosing may-write footprint, not a proven survivor or a
definite overwrite. A future owned footprint must retain that conflict and must
not use the uncertain workspace write as a must-kill. These native geometry
controls do not exercise Buffer conflict planning, so the ownership obligations
above remain open.
