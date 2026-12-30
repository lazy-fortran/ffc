! The bytes of a WebAssembly module: numbers in the forms that it uses, and parts that begin with their length. For a2.f90 and ffc.
! Source: WebAssembly Core Specification 1.0, chapter 5.
module bytes_of_module
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  private
  public :: put, put_number, put_signed, open_part, close_part, set_number, bytes_so_far, write_bytes

  character(len=1), allocatable :: out(:)
  integer :: length = 0

  external :: put_byte

contains

  subroutine put(byte)
    integer, intent(in) :: byte
    character(len=1), allocatable :: longer(:)
    integer :: i
    if (.not. allocated(out)) allocate (out(1048576))
    if (length == size(out)) then
      allocate (longer(2*length))
      do i = 1, length
        longer(i) = out(i)
      end do
      call move_alloc(longer, out)
    end if
    length = length + 1
    out(length) = achar(byte)
  end subroutine put

  subroutine put_number(n)             ! 7 bits in each byte, the lowest first
    integer, intent(in) :: n
    integer :: rest
    rest = n
    do while (rest > 127)
      call put(128 + iand(rest, 127))
      rest = rest/128
    end do
    call put(rest)
  end subroutine put_number

  subroutine put_signed(n)
    integer(int64), intent(in) :: n
    integer(int64) :: rest
    integer :: low
    rest = n
    do
      low = int(iand(rest, 127_int64))
      rest = (rest - low)/128
      if (rest == 0 .and. low < 64) exit
      if (rest == -1 .and. low >= 64) exit
      call put(low + 128)
    end do
    call put(low)
  end subroutine put_signed

  subroutine open_part(place)          ! its number of bytes will stand in 5 bytes
    integer, intent(out) :: place
    integer :: i
    place = length
    do i = 1, 5
      call put(0)
    end do
  end subroutine open_part

  subroutine close_part(place)
    integer, intent(in) :: place
    call set_number(place, length - place - 5)
  end subroutine close_part

  subroutine set_number(place, number)
    integer, intent(in) :: place, number
    integer :: i, rest
    rest = number
    do i = 1, 4
      out(place + i) = achar(128 + iand(rest, 127))
      rest = rest/128
    end do
    out(place + 5) = achar(rest)
  end subroutine set_number

  function bytes_so_far() result(r)
    integer :: r
    r = length
  end function bytes_so_far

  subroutine write_bytes(first, last)
    integer, intent(in) :: first, last
    integer :: i
    do i = first, last
      call put_byte(ichar(out(i)))
    end do
  end subroutine write_bytes
end module bytes_of_module
