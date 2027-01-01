! Translates the modules of the runtime library, which programs then get without reading its source. The output, see stored_library.f90,
! belongs behind a program for fortran_to_a2. It is made for one processor.
program store_library
  use buffers, only: buffer, open_buffer, put_byte_to, put_text
  use fortran_tokens, only: spelling, token
  use names, only: enter_text
  use front_end, only: open_front_end, read_program
  use tree, only: node
  use rule_numbers, only: r_module
  use program_units, only: open_meaning, find_meaning
  use omp_directives, only: find_directives
  use module_interfaces, only: open_module_interfaces, write_module_interface
  use ir, only: open_code
  use ir_writer, only: code
  use data_image, only: constants, open_data
  use messages, only: makes_objects, runs_on_arm64, runs_on_avx2, runs_on_fma
  use processor, only: keeps_distance, is_arm64, has_avx2, has_fma
  use a2_lines, only: is_library, makes_object
  use a2_output, only: open_a2
  use stored_library, only: open_stored_library, write_stored_units, write_members
  use fortran_values, only: open_values
  use fortran_output, only: write_program
  use c_calls, only: call_fast_functions
  implicit none
  external :: put_byte
  type(buffer) :: output
  integer :: n, i
  is_library = .true.
  call open_front_end()
  call open_meaning()
  call open_values()
  call read_program()
  is_arm64 = runs_on_arm64
  has_avx2 = runs_on_avx2
  has_fma = runs_on_fma
  call find_directives()
  call open_module_interfaces(.false.)
  call open_buffer(output, 100000)
  call put_text(output, '!$fo language(2023)')       ! the program in front of it can have another one
  call put_byte_to(output, 10)
  n = node(1)%child
  do while (n > 0)
    if (node(n)%kind == r_module) then
      if (.not. is_internal_module(node(node(n)%child)%token)) call write_module_interface(n, output)
    end if
    n = node(n)%next
  end do
  call put_byte_to(output, 0)
  if (makes_objects) output%length = 0               ! an archive needs no interfaces
  makes_object = makes_objects
  keeps_distance = .not. makes_objects
  call find_meaning(1)
  call open_stored_library()
  call open_code(code)
  call open_data()
  call open_a2()
  call write_program(1)
  if (makes_objects) call call_fast_functions(code)
  if (makes_objects) call write_members(code, constants, spelling, output)
  if (.not. makes_objects) call write_stored_units(code, constants, spelling, output)
  do i = 1, output%length
    call put_byte(ichar(output%c(i)))
  end do

contains

  ! Only other modules of the library use it, so ffc needs its code, but not its interface
  function is_internal_module(t) result(answer)      ! t: the word module in front of its name
    integer, intent(in) :: t
    logical :: answer
    character(len=24), parameter :: internal(10) = ['ffc_rt_constants        ', 'ffc_rt_many_digits      ', &
      'ffc_rt_elementary_tables', 'ffc_rt_powers_of_ten    ', 'ffc_rt_number           ', 'ffc_rt_edit             ', &
      'ffc_rt_units            ', 'ffc_rt_system           ', 'ffc_rt_fast_tables      ', &
      'ffc_rt_piece_tables     ']
    integer :: i, name
    answer = .false.
    do i = 1, size(internal)
      call enter_text(spelling, internal(i)(1:len_trim(internal(i))), name)
      if (token(t + 1)%value == name) answer = .true.
    end do
  end function is_internal_module

end program store_library
