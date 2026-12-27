! Translates the text form of the intermediate representation into the language of A2.
program ir_to_a2
  use names, only: name_table, open_names
  use ir, only: code_list, open_code
  use ir_text, only: read_ir
  use a2_output, only: open_a2, write_a2, close_a2, a2_text
  implicit none
  external :: put_byte
  type(name_table) :: table
  type(code_list) :: list
  integer :: i
  call open_names(table)
  call open_code(list)
  call read_ir(list, table)
  call open_a2()
  call write_a2(list, table)
  call close_a2()
  do i = 1, a2_text%length
    call put_byte(ichar(a2_text%c(i)))
  end do
end program ir_to_a2
