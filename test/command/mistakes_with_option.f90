program mistakes_with_option
  implicit none
  structure /pair/
    integer first
    real second
  end structure
  record /pair/ p
  integer :: i
  p.first = 1
  i = p.third
  do i = 1, 3 +
    p.first = i
  end do
  i = 'a' + 1
end program mistakes_with_option
