! same_type_as and extends_type_of do not consider kind type parameters, type is and class is do (Fortran 2023, 16.9.86)
module kinds_m
  implicit none
  type :: base_t(k)
    integer, kind :: k = 4
    real(k) :: x = 0
  end type base_t
  type, extends(base_t) :: child_t(k2)
    integer, kind :: k2 = 4
    integer(k2) :: i = 0
  end type child_t
  type :: other_t
    integer :: j = 0
  end type other_t
contains
  logical function is_same(a, b)
    class(*), intent(in) :: a, b
    is_same = same_type_as(a, b)
  end function is_same

  logical function extends(a, b)
    class(*), intent(in) :: a, b
    extends = extends_type_of(a, b)
  end function extends

  integer function kind_of(a)
    class(*), intent(in) :: a
    kind_of = 0
    select type (a)
    type is (base_t(4))
      kind_of = 4
    type is (base_t(8))
      kind_of = 8
    class is (base_t(8))
      kind_of = 80
    end select
  end function kind_of

  subroutine take(a, b, c)
    class(*), optional :: a, b(:)
    integer, optional :: c(:)
    if (present(b) .or. present(c)) error stop 10
    if (present(a)) then
      if (kind_of(a) /= 0) error stop 11
    end if
  end subroutine take
end module kinds_m

program kinds_of_types
  use kinds_m
  implicit none
  type(base_t(4)) :: b4
  type(base_t(8)) :: b8
  type(child_t(8, 4)) :: c8
  type(child_t(4, 8)) :: c4
  type(other_t) :: o
  if (.not. is_same(b4, b8) .or. .not. is_same(c8, c4)) error stop 1
  if (is_same(b4, c4) .or. is_same(b4, o) .or. is_same(o, 1)) error stop 2
  if (.not. extends(c8, b4) .or. extends(b4, c8) .or. extends(c8, o)) error stop 3
  if (kind_of(b4) /= 4 .or. kind_of(b8) /= 8 .or. kind_of(c8) /= 80 .or. kind_of(c4) /= 0) error stop 4
  call take()
  call take(3)
  print '(a)', 'pass'
end program kinds_of_types
