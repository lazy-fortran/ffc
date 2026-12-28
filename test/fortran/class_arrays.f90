! Arrays of classes: components, results, sources, bounds, arrays of unknown rank
module class_boxes
  type t
    integer :: a
  end type
  type, extends(t) :: u
    integer :: b
  end type
  type any_matrix
    class(*), allocatable :: value(:,:)
  end type
  type cell
     real :: w = 0
  end type
  type c2
     class(t), allocatable :: v(:)
  end type
contains
  real function tot(x) result(s)
    class(cell), intent(in) :: x(:)
    s = sum(x%w)
  end function
  subroutine probe(c, s)
    class(cell), intent(in) :: c(..)
    real, intent(out) :: s
    s = -1
    select rank(c)
    rank (1)
      s = tot(c)
    end select
  end subroutine
  subroutine pr2(c, s)
    type(cell), intent(in) :: c(..)
    real, intent(out) :: s
    call probe(c, s)
  end subroutine
  function bar(this) result(uptr)
    class(any_matrix), target, intent(in) :: this
    class(*), pointer :: uptr(:,:)
    uptr => this%value
  end function
  function build(this) result (res)
    class(*) :: this(:,:)
    type(any_matrix) :: res
    res%value = this
  end function
  subroutine show(x)
    class(*), intent(in) :: x(:,:)
    select type (x)
    type is (integer)
      print *, 'i', shape(x), x
    type is (character(*))
      print *, 'c', len(x), shape(x), x
    end select
  end subroutine
end module
use class_boxes
implicit none
type(cell) :: c(3)
real :: s
class(*), allocatable :: up(:,:)
class(t), allocatable :: z(:), y(:)
type(any_matrix) :: am
type(c2) :: q
c%w = 2
call probe(c, s); print *, s
call pr2(c, s); print *, s
call show(reshape([1,2,3,4],[2,2]))
am = build(reshape([1,2,3,4],[2,2]))
call show(am%value)
call show(bar(am))
up = bar(am)
call show(up)
up = bar(build(reshape(['ab','cd','ef','gh'],[2,2])))
call show(up)
z = [u(1,2), u(3,4)]
print *, storage_size(z), size(z), z%a
y = cshift(z, 1)
print *, storage_size(y), size(y), y%a
q = c2([t(1), t(2)])
print *, storage_size(q%v), size(q%v), q%v%a
end
