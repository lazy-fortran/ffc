! Constant values as bytes of data, and texts.
module c_initial_values
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer
  use ir, only: add_operation, type_bytes, t_none, t_u8, o_data, o_end_data, o_constant, o_address, o_procedure_address
  use data_image, only: constants, put_byte_in_image, byte_in_image, put_address_in_image
  use c_tree, only: node, n_constant, n_data, n_procedure, n_convert
  use c_types, only: is_integer, is_pointer, stack_type
  use c_tokens, only: stop_with
  use c_symbols, only: own_name
  implicit none
  private
  public :: open_texts, put_in_image, put_bits_in_image, write_text

  integer, allocatable :: text_name(:)               ! name in the output of a text with this number

contains

  subroutine open_texts()
    integer :: i
    allocate (text_name(100000))
    do i = 1, size(text_name)
      text_name(i) = 0
    end do
  end subroutine open_texts

  subroutine put_in_image(place, n)                  ! a scalar value
    integer, intent(in) :: place, n
    integer :: i, m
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
    case (n_data)
      call put_address_in_image(place, node(m)%name, node(m)%value, o_address)
    case (n_procedure)
      call put_address_in_image(place, node(m)%name, node(m)%value, o_procedure_address)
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

end module c_initial_values
