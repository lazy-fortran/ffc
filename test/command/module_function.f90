! A module function without an interface body: its length of the result uses the argument, and loc makes it a target
module module_function
  implicit none
  interface diagonal
    module function diagonal_of(a) result(res)
      real, intent(in) :: a(:, :)
      real :: res(minval(shape(a)))
    end function diagonal_of
  end interface diagonal
contains
  module function twice(x) result(res)
    real, intent(in) :: x(:, :)
    real :: res(size(x, 1))
    res = 2*diagonal(x)
  end function twice
  integer(8) function place(x)
    integer, intent(in) :: x
    place = loc(x)
  end function place
end module module_function
submodule (module_function) parts
contains
  module procedure diagonal_of
    integer :: i
    do i = 1, size(res)
      res(i) = a(i, i)
    end do
  end procedure diagonal_of
end submodule parts
