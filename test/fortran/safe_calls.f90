! Parts of arrays as arguments that nothing frees meanwhile, loops without checks, empty sections at the end
module m
  implicit none
  private
  public :: buffer, push
  type :: buffer
    integer, allocatable :: c(:)
    integer :: length = 0
  end type buffer
contains
  subroutine push(b, value)
    type(buffer), intent(inout) :: b
    integer, intent(in) :: value
    b%length = b%length + 1
    b%c(b%length) = value
  end subroutine push
end module m

program p
  use m, only: buffer, push
  implicit none
  external :: put_byte
  type(buffer) :: b
  integer, allocatable :: other(:)
  allocate (b%c(5), other(3))
  other(1) = 66
  call push(b, 65)
  call push(b, b%c(1))
  call push(b, other(1))
  call free_and_use(other, b%c(1))
  call show(b%c(1:b%length))
  call show(b%c(6:5))
  call letters('xyz')
  call put_byte(10)
contains
  subroutine free_and_use(a, n)
    integer, allocatable, intent(inout) :: a(:)
    integer, intent(in) :: n
    deallocate (a)
    call put_byte(n)
  end subroutine free_and_use

  subroutine show(a)
    integer, intent(in) :: a(:)
    integer :: i
    do i = 1, size(a)
      call put_byte(a(i))
    end do
    do i = 3, 1, -1
      if (i <= size(a)) call put_byte(a(i))
    end do
  end subroutine show

  subroutine letters(t)
    character(len=*), intent(in) :: t
    integer :: i
    do i = 1, len(t)
      call put_byte(ichar(t(i:i)))
    end do
  end subroutine letters
end program p
