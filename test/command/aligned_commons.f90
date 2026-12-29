! Places of the variables of a common block, which options change
program aligned_commons
  implicit none
  character :: c
  real(8) :: x
  integer :: i
  common /mixed/ c, x, i
  c = 'a'
  x = 1.5d0
  i = 7
  call show()
end program aligned_commons
subroutine show()
  implicit none
  character :: c
  real(8) :: x
  integer :: i
  common /mixed/ c, x, i
  print *, c, x, i, loc(x) - loc(c), loc(i) - loc(c)
end subroutine show
