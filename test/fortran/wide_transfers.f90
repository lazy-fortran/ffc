! Numbers of kinds 10 and 16 in formatted, list-directed and unformatted transfers.
program wide_transfers
  implicit none
  real(16) :: a, c(2), r
  real(10) :: x
  complex(16) :: z
  complex(10) :: y
  integer(16) :: i
  character(200) :: s
  a = 1.0_16/3; x = 1.0_10/3
  print *, a
  print *, x
  print *, -a, 1e-4900_16, 1.5_10, 0.0_16, 12345678.0_16, 1e40_16
  print *, cmplx(a, 2, 16)
  print *, cmplx(x, 2, 10)
  i = 170141183460469231731687303715884105727_16
  print *, i, -i
  print *, 5_16
  write (*, '(f40.30, es50.40, g20.10, en30.10)') a, a, a, a
  write (*, '(f30.20, es40.30, g20.10, e30.10e5)') x, x, x, x
  write (*, '(i45, i3, z34, b10, o8, i0)') i, 5_16, i, 5_16, 64_16, -7_16
  s = '1.25 0.5 (1.5,2.5) 3'
  read (s, *) a, x, z, i
  print *, a, x, z, i
  read (s, '(f4.2,f4.1)') r, x
  print *, r, x
  c = [1, 2]
  write (s, *) c
  print *, trim(s)
  y = z
  print *, y, tiny(a), huge(a), tiny(x), huge(x), a/0, sqrt(-a)
  open (10, status='scratch', form='unformatted'); write (10) a, x, z, y, i; rewind (10)
  read (10) r, x, z, y, i; print *, r, x, z, y, i
end program
