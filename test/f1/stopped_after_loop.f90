! Has to stop with status 2 and the number of the marked line
program p
  implicit none
  external :: put_byte
  integer, allocatable :: a(:)
  integer :: n, fixed(4)
  character(len=8) :: text
  allocate (a(5))
  n = 6
  text = 'abcdefgh'
  fixed(1) = 0
  call put_byte(65)
  call work(a, text, n)
  call put_byte(66)
contains
  subroutine work(b, t, n)
    integer, intent(inout) :: b(:)
    character(len=*), intent(in) :: t
    integer, intent(in) :: n
    integer :: i
    i = n
    do i = 1, size(b)
      b(i) = i
    end do
    b(i) = 1
  end subroutine work

  subroutine take(c)
    integer, intent(inout) :: c(:)
    c(1) = size(c)
  end subroutine take

  subroutine look(s)
    character(len=*), intent(in) :: s
    if (s == 'x') call put_byte(67)
  end subroutine look
end program p
