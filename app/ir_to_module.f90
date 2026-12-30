! Translates the text form of the intermediate representation into a WebAssembly module.
program ir_to_module
  use names, only: name_table, open_names
  use ir, only: code_list, open_code, plain_calls
  use ir_text, only: read_ir
  use module_output, only: open_module, write_module, close_module
  implicit none
  type(name_table) :: table
  type(code_list) :: list
  call open_names(table)
  call open_code(list)
  call read_ir(list, table)
  call plain_calls(list)
  call open_module(table)
  call write_module(list, table)
  call close_module(table)
end program ir_to_module
