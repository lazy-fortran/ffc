! Optional arguments of each kind that are absent: loops must not load their descriptions in front of the question
module absent
  implicit none
  type t
    real(8), allocatable :: v(:), w(:, :)
    integer :: n
    real(8) :: big(200)
  end type
contains
  subroutine own(q, k, x, s, o, a, p, c)               ! each of them can be absent
    real(8), intent(inout) :: q
    integer, intent(in) :: k
    real(8), intent(inout), optional :: x(0:), s
    type(t), intent(inout), optional :: o
    real(8), allocatable, intent(inout), optional :: a(:)
    real(8), pointer, intent(in), optional :: p(:)
    character(*), intent(in), optional :: c
    integer :: i, j
    do j = 0, 1
      do i = 0, k - 1
        q = q + i
        if (present(x)) x(i) = x(i) + q
        if (present(s)) s = s + q
        if (present(o)) then
          o%v(i + 1) = o%v(i + 1) + o%n
          o%w(i + 1, j + 1) = o%big(i + 190) + o%w(i + 1, 1)
        end if
        if (present(a)) a(i + 1) = a(i + 1) + 1
        if (present(p)) p(i + 1) = p(i + 1) + 2
        if (present(c)) q = q + len(c)
      end do
    end do
  end subroutine
  subroutine inner(x, o, a, q, i)
    real(8), intent(inout) :: x(0:), q
    type(t), intent(inout) :: o
    real(8), allocatable, intent(inout) :: a(:)
    integer, intent(in) :: i
    x(i) = x(i) + q
    o%v(i + 1) = o%v(i + 1) + o%n
    o%w(i + 1, 1) = o%big(i + 190) + o%w(i + 1, 1)
    a(i + 1) = a(i + 1) + 1
  end subroutine
  subroutine called(q, k, x, o, a)
    real(8), intent(inout) :: q
    integer, intent(in) :: k
    real(8), intent(inout), optional :: x(0:)
    type(t), intent(inout), optional :: o
    real(8), allocatable, intent(inout), optional :: a(:)
    integer :: i, j
    do j = 0, 1
      do i = 0, k - 1
        q = q + i
        if (present(x)) call inner(x, o, a, q, i)
        if (.not. present(x)) q = q + 1
      end do
    end do
  end subroutine
  subroutine sums(q, k, influence, self)
    real(8), intent(out) :: q
    integer, intent(in) :: k
    real(8), intent(inout), optional :: influence(0:, 0:, 0:)
    real(8), intent(out), optional :: self
    integer :: n(3), a, b, c
    real(8) :: g
    q = 0
    if (present(self)) self = 0
    do c = 0, k/2
      do b = 0, k/2
        do a = 0, k/2
          n = [a, b, c]
          g = 0
          if (any(n /= 0)) g = 1d0/(a + b + c)
          q = q + g*g
          if (present(self)) self = self + g
          if (present(influence)) call fill(influence, n, k, g)
        end do
      end do
    end do
  end subroutine
  subroutine fill(influence, n, k, g)
    real(8), intent(inout) :: influence(0:, 0:, 0:)
    integer, intent(in) :: n(3), k
    real(8), intent(in) :: g
    integer :: sx, sy, sz
    do sz = -1, 1, 2
      do sy = -1, 1, 2
        do sx = -1, 1, 2
          influence(modulo(sx*n(1), k), modulo(sy*n(2), k), modulo(sz*n(3), k)) = g
        end do
      end do
    end do
  end subroutine
end module absent
program absent_arguments
  use absent
  implicit none
  real(8) :: q, x(0:7), s, f(0:7, 0:7, 0:7)
  real(8), allocatable :: a(:)
  real(8), pointer :: pp(:)
  type(t) :: o; integer :: i
  allocate (o%v(8), o%w(8, 2), a(8), pp(8)); o%v = 1; o%w = 2; o%n = 3; o%big = [(i, i=1, 200)]; a = 0; pp = 0
  x = 0; s = 0
  q = 0; call own(q, 8); print '(f12.3)', q
  call called(q, 8); print '(f12.3)', q
  call own(q, 8, x, s, o, a, pp, 'abc'); print '(4f12.3)', q, s, x, o%v, o%w, a, pp
  call called(q, 8, x, o, a); print '(4f12.3)', q, x, o%v, o%w, a
  call sums(q, 8); print '(f12.6)', q
  f = -1; call sums(q, 8, f, s); print '(3f12.6)', q, s, sum(f)
end program absent_arguments
