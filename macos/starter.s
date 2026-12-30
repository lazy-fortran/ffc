// Assembly of `start` in starter.f90, as function of C: x0 end of the stack, x1 table of operations, x2 `answer`. The program stands behind.
// A program that returns stops with status 0
  mov x28, x0
  mov x19, x1
  str x2, [x19, #40]
  adr x9, 1f
  str x9, [x19]
  adr x9, 2f
  str x9, [x19, #8]
  adr x9, 3f
  str x9, [x19, #16]
  adr x9, 4f
  str x9, [x19, #24]
  adr x9, 5f
  str x9, [x19, #32]
  adr x9, 6f
  str x9, [x28, #-8]!
  b 9f
1: mov x0, #4096
  b 7f
2: mov x0, #4097
  b 7f
3: mov x0, #4098
  b 7f
4: mov x0, #4099
  b 7f
6: mov x19, #0
5: mov x0, #4100
7: mov x1, x19
  ldr x9, 8f
  blr x9
  mov x19, x0
  ldr x9, [x28], #8
  br x9
  .balign 8
8: .quad 0                 // address of `answer`
9:
