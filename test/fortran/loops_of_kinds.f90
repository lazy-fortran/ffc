! Narrow numbers in wide operations: how a loop with several rounds at once keeps signs, against one element at a time.
module narrow_numbers
  use, intrinsic :: iso_fortran_env, only: int8, int16, int32, int64
  implicit none
contains
  subroutine shifts(a, b, c, n)
    integer, intent(in) :: n
    integer(int8), intent(in) :: b(*)
    integer(int16), intent(in) :: c(*)
    integer(int32), intent(out) :: a(*)
    integer :: i
    do i = 1, n
      a(i) = int(iand(ishft(int(b(i), int64), -17), 32767_int64)) + int(iand(ishft(int(c(i), int32), -9), 1023))
    end do
  end subroutine shifts
  subroutine back(a, b, n)
    integer, intent(in) :: n
    integer(int32), intent(in) :: b(*)
    integer(int32), intent(out) :: a(*)
    integer :: i
    do i = 1, n
      a(i) = int(ishft(ishft(int(b(i), int64), -8), 4), int32)
    end do
  end subroutine back
  function joined(b, c, n) result(s)
    integer, intent(in) :: n
    integer(int16), intent(in) :: b(*), c(*)
    integer(int64) :: s
    integer :: i
    s = 0
    do i = 1, n
      s = ior(s, ishft(int(b(i), int64), -15)) + shifta(int(c(i), int64), 3)
    end do
  end function joined
  function bits(b, n) result(s)
    integer, intent(in) :: n
    integer(int8), intent(in) :: b(*)
    integer(int64) :: s
    integer :: i
    s = 0
    do i = 1, n
      s = ieor(s, ishft(int(b(i), int64), -20))
    end do
  end function bits
  subroutine products(a, b, c, n)
    integer, intent(in) :: n
    integer(int8), intent(in) :: b(*)
    integer(int16), intent(in) :: c(*)
    integer(int64), intent(out) :: a(*)
    integer :: i
    do i = 1, n
      a(i) = merge(int(b(i), int64)*70000 - c(i), int(c(i), int64)*255, b(i)*3 < c(i))
    end do
  end subroutine products
end module narrow_numbers
program several_kinds
  use narrow_numbers
  implicit none
  integer(int8) :: b(60)
  integer(int16) :: c(60)
  integer(int32) :: d(60), a(60)
  integer(int64) :: l(60)
  integer :: i, n
  b = [(int(mod(i*37, 255) - 127, int8), i = 1, 60)]
  c = [(int(mod(i*4999, 65535) - 32767, int16), i = 1, 60)]
  d = [(i*(-1)**i*7654321, i = 1, 60)]
  do n = 0, 40, 5
    a = 0
    l = 0
    call shifts(a, b(3:), c, n)
    print *, a(:41)
    call back(a, d, n)
    print *, a(:41)
    call products(l, b, c(2:), n)
    print *, l(:41)
    print *, joined(c, c(9:), n), bits(b, n)
  end do
end program several_kinds
