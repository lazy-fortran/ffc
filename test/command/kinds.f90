program kinds                                        ! with -fdefault-integer-8 and -fdefault-real-8
  implicit none
  integer :: i, values(3), status
  logical :: is_large
  real :: r
  double precision :: d
  complex :: z
  character(len=20) :: s
  values = [3, 5000000000, 1]
  write (s, '(i0)', iostat=status) values(2)
  read (s, *) i
  is_large = i > 2**31
  r = 1.0/3
  d = 1.0d0/3
  z = (1.0, 2.0)*r
  print *, i, is_large, r, d, z, sqrt(2.0), nint(4.0e9), dble(r), abs(cmplx(3*nint(3*r), 4))
  print *, kind(i), kind(is_large), kind(r), kind(d), kind(z), kind(1), kind(1.0), kind(1d0), kind(values > 1)
  print *, shape(values), size(values), maxloc(values), sum(values), index(s, '0'), status, ishft(1, 40), storage_size(is_large)
  if (verify(s, ' 05', is_large) /= 0 .or. scan(s, '5', is_large) /= 1) print *, 'letters'
  if (selected_real_kind(int(i/50000000)) /= -1) print *, 'selected kind'
  print *, merge(1, 2, is_large), count(values > 2), reshape([1, 2, 3, 4], [2, 2]), transfer(1.0, 1), bit_size(1)
end program kinds
