! addresses of parts of components
program p
  use iso_c_binding
  implicit none
  type, bind(c) :: t1
    integer(c_int) :: i(5)
  end type
  type, bind(c) :: t2
    type(t1) :: t(5, 5)
  end type
  type(t2), target :: x
  integer(c_int), pointer :: k
  integer :: i, j, m
  do j = 1, 5
    do i = 1, 5
      x%t(i, j)%i = [(100*i + 10*j + m, m = 1, 5)]
    end do
  end do
  i = 2
  call c_f_pointer(c_loc(x%t(5, i:3)%i(1)), k)
  print *, k
  call c_f_pointer(c_loc(x%t(i, i)%i(i:)), k)
  print *, k
  call c_f_pointer(c_loc(x%t(3, 4)%i), k)
  print *, k
end program
