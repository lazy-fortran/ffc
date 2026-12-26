! Operations with texts and messages for programs translated by ffc. The compiler calls these procedures by their names.
module ffc
  implicit none
  private
  public :: assign, compare, find, trimmed, wrong_state

contains

  ! The rest is filled with spaces. forward = 0: source and target overlap, and the target stands behind the source
  subroutine assign(target, source, forward)
    character(len=*), intent(inout) :: target
    character(len=*), intent(in) :: source
    integer, intent(in) :: forward
    integer :: i, count
    count = min(len(target), len(source))
    if (forward /= 0) then
      do i = 1, count
        target(i:i) = source(i:i)
      end do
    else
      do i = count, 1, -1
        target(i:i) = source(i:i)
      end do
    end if
    do i = count + 1, len(target)
      target(i:i) = ' '
    end do
  end subroutine assign

  function compare(a, b) result(order)               ! -1, 0, 1: a stands in front of b, is equal, stands behind it
    character(len=*), intent(in) :: a, b
    integer :: order, i, x, y
    order = 0
    do i = 1, max(len(a), len(b))
      x = 32
      y = 32
      if (i <= len(a)) x = ichar(a(i:i))
      if (i <= len(b)) y = ichar(b(i:i))
      if (x /= y) then
        order = 1
        if (x < y) order = -1
        return
      end if
    end do
  end function compare

  function find(text, part) result(place)            ! index
    character(len=*), intent(in) :: text, part
    integer :: place, i
    do place = 1, len(text) - len(part) + 1
      i = 1
      do while (i <= len(part))
        if (text(place + i - 1:place + i - 1) /= part(i:i)) exit
        i = i + 1
      end do
      if (i > len(part)) return
    end do
    place = 0
  end function find

  function trimmed(text) result(length)              ! len_trim
    character(len=*), intent(in) :: text
    integer :: length
    do length = len(text), 1, -1
      if (text(length:length) /= ' ') return
    end do
    length = 0
  end function trimmed

  subroutine wrong_state()                           ! of an array in allocate or deallocate
    external :: put_error_byte
    character(len=*), parameter :: message = 'allocate or deallocate: wrong state of the array'
    integer :: i
    do i = 1, len(message)
      call put_error_byte(ichar(message(i:i)))
    end do
    call put_error_byte(10)
    stop 2
  end subroutine wrong_state

end module ffc
