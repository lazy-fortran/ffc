module pair_module
  implicit none
  type :: pair_t
    integer :: first, second
  end type pair_t
contains
  subroutine set_first(p)
    type(pair_t), intent(inout) :: p
    p%first = 1
  end subroutine set_first
  subroutine set_second(p)
    type(pair_t), intent(inout) :: p
    p%second = p%first + 1
  end subroutine set_second
  subroutine show(p)
    type(pair_t), intent(in) :: p
    print *, p%first, p%second
  end subroutine show
end module pair_module
