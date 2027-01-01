! The bytes of data with an initial value, collected in any order and then written as operations. Fortran and C use it.
module data_image
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to
  use ir, only: code_list, open_code, add_operation, t_none, t_u8, t_u64, o_data, o_end_data, o_zeros, o_constant, &
                o_fixed
  implicit none
  private
  public :: constants, open_data, open_image, keep_image, put_byte_in_image, byte_in_image, &
            is_zero_in_image, repeat_in_image, put_address_in_image, write_image

  type(code_list) :: constants                       ! data of the present unit, apart from its procedures
  type(buffer) :: image

  type :: image_address
    integer :: place, name, kind                     ! kind: o_address or o_procedure_address
    integer(int64) :: value
  end type image_address
  type(image_address), allocatable :: address(:)     ! in the order of their places
  integer :: addresses
  logical :: is_kept                                 ! no program changes the bytes of the image

  integer(int64), parameter :: large = 256

contains

  subroutine open_data()
    call open_code(constants)
    call open_buffer(image, 10000)
    allocate (address(1000))
    addresses = 0
  end subroutine open_data

  subroutine open_image()
    image%length = 0
    addresses = 0
    is_kept = .false.
  end subroutine open_image

  subroutine keep_image()                            ! the optimiser may read it
    is_kept = .true.
  end subroutine keep_image

  subroutine put_byte_in_image(place, byte)          ! place from 0
    integer, intent(in) :: place, byte
    do while (image%length <= place)
      call put_byte_to(image, 0)
    end do
    image%c(place + 1) = achar(byte)
  end subroutine put_byte_in_image

  function byte_in_image(place) result(b)
    integer, intent(in) :: place
    integer :: b
    b = 0
    if (place < image%length) b = ichar(image%c(place + 1))
  end function byte_in_image

  function is_zero_in_image(place, bytes) result(answer)
    integer, intent(in) :: place, bytes
    logical :: answer
    integer :: i
    answer = .false.
    do i = 0, bytes - 1
      if (byte_in_image(place + i) /= 0) return
    end do
    answer = .true.
  end function is_zero_in_image

  subroutine repeat_in_image(from, place, bytes)
    integer, intent(in) :: from, place, bytes
    integer :: i
    do i = 0, bytes - 1
      call put_byte_in_image(place + i, byte_in_image(from + i))
    end do
  end subroutine repeat_in_image

  subroutine put_address_in_image(place, name, value, kind)
    integer, intent(in) :: place, name, kind
    integer(int64), intent(in) :: value
    type(image_address), allocatable :: larger(:)
    integer :: i, k
    if (addresses == size(address)) then
      allocate (larger(2*addresses))
      do i = 1, addresses
        larger(i) = address(i)
      end do
      call move_alloc(larger, address)
    end if
    call put_byte_in_image(place + 7, 0)
    i = addresses
    do while (i > 0)                                 ! the order can differ from the order of the places
      if (address(i)%place < place) exit
      i = i - 1
    end do
    addresses = addresses + 1
    do k = addresses, i + 2, -1
      address(k) = address(k - 1)
    end do
    address(i + 1)%place = place
    address(i + 1)%name = name
    address(i + 1)%value = value
    address(i + 1)%kind = kind
  end subroutine put_address_in_image

  subroutine write_image(name, bytes, alignment)
    integer, intent(in) :: name, alignment
    integer(int64), intent(in) :: bytes
    integer :: at, next, i, zeros
    integer(int64) :: word
    word = alignment
    if (bytes >= large) word = max(word, 64_int64)   ! no access of a loop then touches two lines of the cache
    call add_operation(constants, o_data, t_none, name, word)
    if (is_kept .and. image%length > 0) call add_operation(constants, o_fixed, t_none, 0, 0_int64)
    at = 0
    next = 1
    do while (at < image%length)
      if (next <= addresses) then
        if (address(next)%place == at) then
          call add_operation(constants, address(next)%kind, t_none, address(next)%name, address(next)%value)
          at = at + 8
          next = next + 1
          cycle
        end if
      end if
      zeros = image%length
      if (next <= addresses) zeros = address(next)%place
      i = at
      do while (i < zeros)
        if (byte_in_image(i) /= 0) exit
        i = i + 1
      end do
      if (i > at .and. i == image%length .and. bytes > i) then       ! data of nothing but zeros take no room in the file
        call add_operation(constants, o_zeros, t_none, 0, bytes - at)
        call add_operation(constants, o_end_data, t_none, 0, 0_int64)
        return
      else if (i > at) then
        call add_operation(constants, o_zeros, t_none, 0, int(i - at, int64))
        at = i
      else if (at + 8 <= zeros) then
        word = 0
        do i = 7, 0, -1
          word = ior(ishft(word, 8), int(byte_in_image(at + i), int64))
        end do
        call add_operation(constants, o_constant, t_u64, 0, word)
        at = at + 8
      else
        call add_operation(constants, o_constant, t_u8, 0, int(byte_in_image(at), int64))
        at = at + 1
      end if
    end do
    if (bytes > at) call add_operation(constants, o_zeros, t_none, 0, bytes - at)
    call add_operation(constants, o_end_data, t_none, 0, 0_int64)
  end subroutine write_image

end module data_image
