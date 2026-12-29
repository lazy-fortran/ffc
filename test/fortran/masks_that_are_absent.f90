! gfortran reads a mask without memory and copies from a function result without memory, which is an array of size zero here
program masks_that_are_absent
  integer :: a(4) = [1,5,5,2], b(2,2) = reshape([4,3,2,1],[2,2])
  logical :: m(4) = [.true.,.false.,.true.,.false.]
  logical, allocatable :: none(:), some(:)
  integer, allocatable :: k
  logical, pointer :: q(:) => null()
  integer, allocatable :: list(:)
  allocate(some, source=m)
  call t(a)
  call t(a, m)
  call t(a, m, .true.)
  call u(a)
  call u(a, none)
  call u(a, some)
  print *, findloc(a, 5, mask=q), maxval(a, mask=none), minloc(a, mask=none), minloc(a, mask=some)
  print *, findloc(m, .false., 1), findloc(m, .true., back=.true.)
  call w()
  call w(k)
  k = 3
  call w(k)
  list = made(2)
  print *, list
  list = made(0)
  print *, size(list)
contains
  function made(k) result(x)
    integer, intent(in) :: k
    integer, allocatable :: x(:)
    if (k == 0) return
    allocate (x(k))
    x = 5
  end function made
  subroutine t(a, m, b)
    integer, intent(in) :: a(:)
    logical, optional, intent(in) :: m(:), b
    character(3) :: c(4) = ['abc','zzz','bcd','aaa']
    complex :: z
    z = sum(cmplx(a, 1), mask=m)
    print *, sum(a, mask=m), maxloc(a, mask=m, back=b), findloc(a, 5, m, back=b), maxval(c, mask=m), minval(c, mask=m), z
  end subroutine
  subroutine u(a, m)
    integer, intent(in) :: a(:)
    logical, optional, allocatable, intent(in) :: m(:)
    print *, count(a > 1), sum(a, mask=m), maxval(a, dim=1, mask=m), present(m)
    call v(m)
  end subroutine
  subroutine v(m)
    logical, optional, intent(in) :: m(:)
    print *, 'v', present(m)
  end subroutine
  subroutine w(k)
    integer, optional, allocatable, intent(in) :: k
    call x(k)
  end subroutine
  subroutine x(k)
    integer, optional, intent(in) :: k
    print *, 'x', present(k)
  end subroutine
end program masks_that_are_absent
