! Translates the text form of the intermediate representation into the language of A2.
program ir_to_a2
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to, put_text, put_decimal
  use names, only: name_table, open_names
  use ir, only: code_list, open_code
  use ir_text, only: read_ir_line
  use a2_output, only: open_a2, write_a2, close_a2, a2_text
  implicit none
  external :: get_byte, put_byte, put_error_byte
  type(buffer) :: line, message
  type(name_table) :: table
  type(code_list) :: list
  integer :: byte, lines, i
  logical :: correct
  call open_buffer(line, 200)
  call open_names(table)
  call open_code(list)
  lines = 0
  call get_byte(byte)
  do while (byte >= 0)
    if (byte /= 10) call put_byte_to(line, byte)
    if (byte == 10) then
      lines = lines + 1
      call read_ir_line(line%c(1:line%length), list, table, correct)
      if (.not. correct) call error()
      line%length = 0
    end if
    call get_byte(byte)
  end do
  call open_a2()
  call write_a2(list, table)
  call close_a2()
  do i = 1, a2_text%length
    call put_byte(ichar(a2_text%c(i)))
  end do

contains

  subroutine error()
    integer :: k
    call open_buffer(message, 200)
    call put_text(message, 'line ')
    call put_decimal(message, int(lines, int64))
    call put_text(message, ' is not an operation')
    call put_byte_to(message, 10)
    do k = 1, message%length
      call put_error_byte(ichar(message%c(k)))
    end do
    stop 1
  end subroutine error

end program ir_to_a2
