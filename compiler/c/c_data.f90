! Bytes of objects with an initial value, and texts.
module c_data
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to
  use ir, only: code_list, open_code, add_operation, type_bytes, t_none, t_u8, t_u64, o_data, o_end_data, o_zeros, o_constant, &
                o_address, o_procedure_address
  use c_tree, only: node, n_constant, n_data, n_procedure, n_convert
  use c_types, only: is_integer, is_pointer, stack_type
  use c_tokens, only: token, stop_with
  use c_symbols, only: own_name
  implicit none
  private
  public :: constants, open_data, open_image, put_in_image, put_bits_in_image, put_byte_in_image, write_image, write_text

  type(code_list) :: constants                       ! data of the present unit, apart from its procedures
  type(buffer) :: image
  integer, parameter :: address_limit = 400000
  integer :: addresses                               ! in the image, in the order of their places
  integer :: address_place(address_limit), address_name(address_limit), address_kind(address_limit)
  integer(int64) :: address_value(address_limit)
  integer, allocatable :: text_name(:)               ! name in the output of a text with this number

contains

  subroutine open_data()
    integer :: i
    call open_code(constants)
    call open_buffer(image, 10000)
    allocate (text_name(100000))
    do i = 1, size(text_name)
      text_name(i) = 0
    end do
    addresses = 0
  end subroutine open_data

  subroutine open_image()
    image%length = 0
    addresses = 0
  end subroutine open_image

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

  subroutine put_in_image(place, n)                  ! a scalar value
    integer, intent(in) :: place, n
    integer :: i, k, m
    m = n
    do while (node(m)%kind == n_convert)             ! between pointers and integers of the same size
      if (type_bytes(stack_type(node(m)%type)) /= 8 .or. type_bytes(stack_type(node(node(m)%a)%type)) /= 8) exit
      if (.not. (is_integer(node(m)%type) .or. is_pointer(node(m)%type))) exit
      m = node(m)%a
    end do
    select case (node(m)%kind)
    case (n_constant)
      do i = 1, type_bytes(stack_type(node(m)%type))
        call put_byte_in_image(place + i - 1, int(iand(ishft(node(m)%value, 8 - 8*i), 255_int64)))
      end do
    case (n_data, n_procedure)
      if (addresses == address_limit) call stop_with('too many addresses in a value')
      call put_byte_in_image(place + 7, 0)
      i = addresses
      do while (i > 0)                               ! the order can differ from the order of the places
        if (address_place(i) < place) exit
        i = i - 1
      end do
      addresses = addresses + 1
      do k = addresses, i + 2, -1
        address_place(k) = address_place(k - 1)
        address_name(k) = address_name(k - 1)
        address_kind(k) = address_kind(k - 1)
        address_value(k) = address_value(k - 1)
      end do
      address_place(i + 1) = place
      address_name(i + 1) = node(m)%name
      address_value(i + 1) = node(m)%value
      address_kind(i + 1) = o_address
      if (node(m)%kind == n_procedure) address_kind(i + 1) = o_procedure_address
    case default
      call stop_with('value is not constant')
    end select
  end subroutine put_in_image

  subroutine put_bits_in_image(place, bit, width, n)
    integer, intent(in) :: place, bit, width, n
    integer :: i, at, byte
    if (node(n)%kind /= n_constant) call stop_with('value is not constant')
    do i = 0, width - 1
      at = place + (bit + i)/8
      byte = ishft(1, mod(bit + i, 8))
      if (iand(ishft(node(n)%value, -i), 1_int64) == 1) then
        call put_byte_in_image(at, ior(byte_in_image(at), byte))
      else
        call put_byte_in_image(at, iand(byte_in_image(at), 255 - byte))
      end if
    end do
  end subroutine put_bits_in_image

  subroutine write_image(name, bytes, alignment)
    integer, intent(in) :: name, alignment
    integer(int64), intent(in) :: bytes
    integer :: at, next, i, zeros
    integer(int64) :: word
    call add_operation(constants, o_data, t_none, name, int(alignment, int64))
    at = 0
    next = 1
    do while (at < image%length)
      if (next <= addresses) then
        if (address_place(next) == at) then
          call add_operation(constants, address_kind(next), t_none, address_name(next), address_value(next))
          at = at + 8
          next = next + 1
          cycle
        end if
      end if
      zeros = image%length
      if (next <= addresses) zeros = address_place(next)
      i = at
      do while (i < zeros)
        if (byte_in_image(i) /= 0) exit
        i = i + 1
      end do
      if (i > at) then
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

  ! The bytes of a text, with the 0 behind it. The same text is written once in the whole program. token = 0: made of several tokens
  subroutine write_text(token, bytes, name)
    integer, intent(in) :: token
    type(buffer), intent(in) :: bytes
    integer, intent(out) :: name
    integer :: i
    integer, allocatable :: larger(:)
    if (token > size(text_name)) then
      allocate (larger(2*token))
      do i = 1, size(larger)
        larger(i) = 0
      end do
      do i = 1, size(text_name)
        larger(i) = text_name(i)
      end do
      call move_alloc(larger, text_name)
    end if
    name = 0
    if (token > 0) name = text_name(token)
    if (name > 0) return
    call own_name(0, name)
    if (token > 0) text_name(token) = name
    call add_operation(constants, o_data, t_none, name, 1_int64)
    do i = 1, bytes%length
      call add_operation(constants, o_constant, t_u8, 0, int(ichar(bytes%c(i)), int64))
    end do
    call add_operation(constants, o_constant, t_u8, 0, 0_int64)
    call add_operation(constants, o_end_data, t_none, 0, 0_int64)
  end subroutine write_text

end module c_data
