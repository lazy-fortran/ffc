!$fo language(gnu)
program t
  integer :: i, a(3) = [.true., .false., .true.]
  logical :: l, x(3) = [1, 0, 1]
  logical(1) :: s
  logical, parameter :: p = .true. .xor. .false.
  i = .true.
  l = 2
  s = i
  print *, i, l, s, a, x, p, .not. l
  x = a
  a = .not. x
  l = x(1) .xor. x(2) .and. x(3)
  print *, a, x, l, x .xor. .true.
  i = l
  l = i - 1
  print *, i, l
end program
