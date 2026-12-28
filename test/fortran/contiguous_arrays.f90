!$fo language(gnu)
! Arrays with gaps for dummy arguments without gaps
module bound_procedures_m
  type f
    real :: s = 0
  contains
    procedure :: add
    procedure, nopass :: tot
  end type
contains
  subroutine add(self, a)
    class(f) :: self
    real, contiguous :: a(:)
    self%s = tt(a, size(a))
  end
  subroutine tot(a)
    real :: a(*)
    print *, a(1:3)
  end
  function tt(a, n)
    real a(n)
    tt = sum(a)
  end
end

subroutine bound_procedures()
  use bound_procedures_m
  type(f) :: x
  real v(2, 3)
  v = reshape([1, 2, 3, 4, 5, 6], [2, 3])
  call x%add(v(1, :))
  print *, x%s
  call x%tot(v(2, :))
end subroutine bound_procedures

subroutine cs(a)
  real, contiguous, intent(inout) :: a(:)
  a = 10*a
  if (.not. is_contiguous(a)) print *, 'no'
end

subroutine dummies()
  interface
    subroutine cs(a)
      real, contiguous, intent(inout) :: a(:)
    end
  end interface
  real :: d(6) = [1, 2, 3, 4, 5, 6]
  call cs(d(2::2))
  print *, d
  call f(d(::3))
  call g(d(1:3))
contains
  subroutine f(a)
    contiguous :: a
    real :: a(:)
    a = a + 1
    print *, is_contiguous(a)
  end
  subroutine g(a)
    real, intent(in) :: a(:)
    print *, is_contiguous(a)
  end
end subroutine dummies

module parent_parts_m
  type t3
    integer :: i = 3
  end type
  type, extends(t3) :: t3e
    integer :: j = 33
  end type
contains
  subroutine e(x)
    type(t3) :: x(2, 2)
    print *, x%i
  end
  subroutine e2(x)
    type(t3e) :: x(2, 2)
    x%j = -x%j
  end
  subroutine q(x)
    type(t3e), target :: x(:, :)
    type(t3), pointer :: y(:, :)
    call e2(x)
    y => x%t3
    call e(y)
    call e2(x)
    call e(x%t3)
  end
end

subroutine parent_parts()
  use parent_parts_m
  type(t3e) :: z(4, 4)
  integer i, j
  do i = 1, 4
  do j = 1, 4
    z(j, i)%i = j + 10*i
    z(j, i)%j = 100*(j + 10*i)
  end do
  end do
  call q(z(::2, ::3))
end subroutine parent_parts

module parent_and_whole_m
  type t3
    integer :: i = 3
  end type
  type, extends(t3) :: t3e
    integer :: j = 33
  end type
contains
  subroutine e(x, z)
    type(t3e) :: z(2, 2)
    type(t3) :: x(2, 2)
    print *, z%i
    print *, x%i
  end
  subroutine q(x)
    type(t3e), target :: x(:, :)
    call e(x%t3, x)
  end
end

subroutine parent_and_whole()
  use parent_and_whole_m
  type(t3e) :: z(4, 4)
  integer i, j
  do i = 1, 4
  do j = 1, 4
    z(j, i)%i = j + 10*i
    z(j, i)%j = 100*(j + 10*i)
  end do
  end do
  call q(z(::2, ::3))
end subroutine parent_and_whole

program test
  call bound_procedures()
  call dummies()
  call parent_parts()
  call parent_and_whole()
end program test
