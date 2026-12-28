!$fo language(gnu)
! Final procedures for arrays of a type and of its parent, also with gaps, and memory after them
module both_types_m
  type t3
    integer :: i = 3
  contains
    final :: fini_explicit
  end type
  type, extends(t3) :: t3e
    integer :: j = 33
  contains
    final :: fini_explicit2
  end type
contains
  subroutine fini_explicit(x)
    type(t3) :: x(2, 2)
    print *, 'a', x%i
  end
  subroutine fini_explicit2(x)
    type(t3e) :: x(2, 2)
    print *, 'b', x%i, x%j
    x%j = -x%j
  end
  subroutine q(x)
    class(t3), intent(out) :: x(:, :)
    print *, x%i
  end
end

subroutine both_types()
  use both_types_m
  class(t3), allocatable :: z(:, :)
  integer i, j
  allocate (t3e::z(4, 4))
  select type (z)
  type is (t3e)
    do i = 1, 4
    do j = 1, 4
      z(j, i)%i = j + 10*i
      z(j, i)%j = 100*(j + 10*i)
    end do
    end do
  end select
  call q(z(::2, ::3))
  select type (z)
  type is (t3e)
    print *, z%i
    print *, z%j
  end select
end subroutine both_types

module parent_only_m
  type t3
    integer :: i = 3
  contains
    final :: fini_explicit
  end type
  type, extends(t3) :: t3e
    integer :: j = 33
  end type
contains
  subroutine fini_explicit(x)
    type(t3) :: x(2, 2)
    print *, 'a', x%i
  end
end

subroutine parent_only()
  use parent_only_m
  class(t3), allocatable :: z(:, :)
  integer i, j
  allocate (t3e::z(2, 2))
  select type (z)
  type is (t3e)
    do i = 1, 2
    do j = 1, 2
      z(j, i)%i = j + 10*i
    end do
    end do
  end select
  deallocate (z)
end subroutine parent_only

module without_final_m
  type t3
    integer :: i = 3
  contains
    final :: fini_explicit
  end type
  type, extends(t3) :: t3e
    integer :: j = 33
  end type
contains
  subroutine fini_explicit(x)
    type(t3) :: x(2, 2)
    print *, 'a', x%i
  end
  subroutine fini_explicit2(x)
    type(t3e) :: x(2, 2)
    print *, 'b', x%i, x%j
    x%j = -x%j
  end
  subroutine q(x)
    class(t3), intent(out) :: x(:, :)
    print *, x%i
  end
end

subroutine without_final()
  use without_final_m
  class(t3), allocatable :: z(:, :)
  integer i, j
  allocate (t3e::z(4, 4))
  select type (z)
  type is (t3e)
    do i = 1, 4
    do j = 1, 4
      z(j, i)%i = j + 10*i
      z(j, i)%j = 100*(j + 10*i)
    end do
    end do
  end select
  call q(z(::2, ::3))
  select type (z)
  type is (t3e)
    print *, z%i
    print *, z%j
  end select
end subroutine without_final

module memory_afterwards_m
  type t
    integer :: c = 0
    integer :: d = -1
    integer, allocatable :: v(:)
  contains
    final :: fin
  end type
contains
  function construct(c) result(r)
    integer, intent(in) :: c
    type(t) :: r
    r%c = c
    allocate (r%v(2))
    r%v = c
  end function
  subroutine fin(self)
    type(t), intent(inout) :: self
  end subroutine
  subroutine q
    type(t), allocatable :: y, ya(:)
    allocate (y, source=construct(21))
    if (y%c /= 21 .or. any(y%v /= 21)) error stop "allocate value"
    write (0, *) y%c
    allocate (ya(3), source=construct(22))
    write (0, *) ya%c
    if (any(ya%c /= 22)) error stop "allocate array value"
    if (any(ya(2)%v /= 22)) error stop "allocate array component value"
    write (0, *) 2
  end
end

subroutine memory_afterwards()
  use memory_afterwards_m
  type(t), allocatable :: a2
  type(t) :: b
  b = construct(3)
  allocate (a2, source=b)
  block
    type p
      integer, pointer :: x(:)
    end type
    type(p) :: l(12)
    integer :: i, j
    do i = 1, 12
      allocate (l(i)%x(2))
      do j = 1, i - 1
        if (associated(l(i)%x, l(j)%x)) print *, 'twice', i, j
      end do
    end do
  end block
end subroutine memory_afterwards

program test
  call both_types()
  call parent_only()
  call without_final()
  call memory_afterwards()
end program test
