program t
  integer :: k
  real :: x
  k = int(b'01011101')
  x = real(z'3f800000')
  print *, k, x, bge(z'1234', z'5678'), dshiftl(z'1234',42,1), merge_bits(b'010101', 1234, 42)
  print *, dble(z'400921FB54411744'), ior(z'f0', 5), shiftl(5, 2)
end
