! Loops with several rounds at once against the same calculation element by element, for all lengths and shifted places.
module loops_at_once
  use, intrinsic :: iso_fortran_env, only: int8, int16, int32, int64, real32, real64
  implicit none
contains
  subroutine add_i32(a, b, c, n)
    integer, intent(in) :: n
    integer(int32), intent(in) :: b(n), c(n)
    integer(int32), intent(out) :: a(n)
    integer :: i
    do i = 1, n
      a(i) = b(i) + 3*c(i) - 7
    end do
  end subroutine add_i32
  subroutine mix_i64(a, b, k, n)
    integer, intent(in) :: n
    integer(int64), intent(in) :: b(n), k
    integer(int64), intent(inout) :: a(n)
    integer :: i
    do i = 1, n
      a(i) = ieor(a(i), b(i)*65537) + ishft(b(i), -3) + k
    end do
  end subroutine mix_i64
  subroutine blend(a, b, alpha, n)                   ! pixels of 32 bits, as a painter mixes them
    integer, intent(in) :: n, alpha
    integer(int32), intent(in) :: b(n)
    integer(int32), intent(inout) :: a(n)
    integer :: i, low, high
    do i = 1, n
      low = iand(a(i), 16711935)*alpha + iand(b(i), 16711935)*(256 - alpha)
      high = iand(ishft(a(i), -8), 16711935)*alpha + iand(ishft(b(i), -8), 16711935)*(256 - alpha)
      a(i) = ior(iand(ishft(low, -8), 16711935), iand(high, -16711936))
    end do
  end subroutine blend
  subroutine clip_i16(a, b, n)
    integer, intent(in) :: n
    integer(int16), intent(in) :: b(n)
    integer(int16), intent(out) :: a(n)
    integer :: i
    do i = 1, n
      a(i) = int(min(max(int(b(i)), -1000), 2000), int16)
    end do
  end subroutine clip_i16
  subroutine half_i8(a, b, n)
    integer, intent(in) :: n
    integer(int8), intent(in) :: b(n)
    integer(int8), intent(out) :: a(n)
    integer :: i
    do i = 1, n
      a(i) = int(iand(iand(int(b(i)), 255)*77 + 128, 65535)/256, int8)
    end do
  end subroutine half_i8
  function total(a, n) result(s)
    integer, intent(in) :: n
    integer(int32), intent(in) :: a(n)
    integer(int64) :: s
    integer :: i, bits, both
    s = 5
    bits = 0
    both = -1
    do i = 1, n
      s = s + a(i)
      bits = ieor(bits, a(i))
      both = iand(both, ior(a(i), 7))
    end do
    s = 3*s + bits + 5*int(both, int64)
  end function total
  subroutine reals(a, b, c, n)
    integer, intent(in) :: n
    real(real64), intent(in) :: b(n), c(n)
    real(real64), intent(out) :: a(n)
    integer :: i
    do i = 1, n
      a(i) = sqrt(b(i)*b(i) + c(i)*c(i))/(1 + b(i)) - c(i)
    end do
  end subroutine reals
  subroutine short_reals(a, b, n)
    integer, intent(in) :: n
    real(real32), intent(in) :: b(n)
    real(real32), intent(out) :: a(n)
    integer :: i
    do i = 1, n
      a(i) = b(i)*2.5 + 1
    end do
  end subroutine short_reals
  subroutine choose(a, b, n)
    integer, intent(in) :: n
    integer(int32), intent(in) :: b(n)
    integer(int32), intent(inout) :: a(n)
    integer :: i, x
    do i = 1, n
      x = a(i)
      if (b(i) > x .and. b(i) /= 77) x = b(i)
      a(i) = x
    end do
  end subroutine choose
  subroutine change(a, b, n)                         ! kinds with other widths
    integer, intent(in) :: n
    integer(int16), intent(in) :: b(n)
    real(real64), intent(out) :: a(n)
    integer :: i
    do i = 1, n
      a(i) = b(i)*0.5d0
    end do
  end subroutine change
  subroutine shift_down(a, n, d)                     ! each round reads what later ones write or earlier ones wrote
    integer, intent(in) :: n, d
    integer(int32), intent(inout) :: a(*)
    integer :: i
    do i = 1, n
      a(i + 40) = a(i + 40 - d) + 1
    end do
  end subroutine shift_down
end module loops_at_once
program many_at_once
  use loops_at_once
  implicit none
  integer, parameter :: m = 100
  integer(int32) :: a(m), b(m), c(m), x(200)
  integer(int64) :: la(m), lb(m), check
  integer(int16) :: sa(m), sb(m)
  integer(int8) :: ta(m), tb(m)
  real(real64) :: ra(m), rb(m), rc(m)
  real(real32) :: qa(m), qb(m)
  integer :: n, i, d, p
  check = 0
  do i = 1, m
    b(i) = int(mod(i*1103515245_int64 + 12345, 2147483647_int64))
    c(i) = i*i*(-1)**i
    lb(i) = b(i)*3_int64**20
    sb(i) = int(mod(b(i), 32000)*(-1)**(i/3), int16)
    tb(i) = int(mod(b(i), 127)*(-1)**i, int8)
    rb(i) = i*0.25d0
    rc(i) = 10 - i*0.5d0
    qb(i) = i*0.125
  end do
  do p = 1, 3
    do n = 0, 70
      a = -1; la = 9; sa = -3; ta = 5; ra = 0; qa = 0
      call add_i32(a(p), b, c(p), n)
      call sum_up(int(a, int64))
      call mix_i64(la(p), lb, 99_int64, n)
      call sum_up(la)
      a = c
      call blend(a, b(p), 37*p, n)
      call sum_up(int(a, int64))
      call clip_i16(sa(p), sb, n)
      call sum_up(int(sa, int64))
      call half_i8(ta, tb(p), n)
      call sum_up(int(ta, int64))
      call sum_up([total(b(p), n), total(c, n)])
      call reals(ra(p), rb, rc, n)
      call sum_up(int(ra*1000, int64))
      call short_reals(qa, qb(p), n)
      call sum_up(int(qa*8, int64))
      a = c
      call choose(a, b(p), n)
      call sum_up(int(a, int64))
      call change(ra, sb(p), n)
      call sum_up(int(ra*2, int64))
    end do
    print *, p, check
  end do
  do d = -33, 33
    x = [(i*i, i = 1, 200)]
    call shift_down(x, 90, d)
    call sum_up(int(x, int64))
  end do
  print *, check, a(1:5), sa(1:5), ta(1:5)
contains
  subroutine sum_up(list)
    integer(int64), intent(in) :: list(:)
    integer :: k
    do k = 1, size(list)
      check = mod(check*31 + list(k), 1000000007_int64)
    end do
  end subroutine sum_up
end program many_at_once
