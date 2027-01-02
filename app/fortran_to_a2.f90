! Translates a Fortran program into the language of A2. Input: the program and behind it the runtime library, either as store_library has
! translated it or its modules in Fortran, which library/files.txt lists. In front of the output belong program_start.a2 and library/memory.a2.
program fortran_to_a2
  use fortran_tokens, only: spelling
  use front_end, only: open_front_end, read_program
  use program_units, only: open_meaning, find_meaning
  use ir, only: open_code
  use ir_writer, only: code
  use data_image, only: constants, open_data
  use a2_lines, only: a2_text, makes_object
  use fixed_data, only: note_fixed_data
  use a2_output, only: open_a2, place_empty_data, write_a2, close_a2
  use stored_library, only: add_stored_data, open_stored_library, read_stored_library, add_stored_procedures
  use fortran_values, only: open_values
  use defined_transfer, only: open_defined_transfer
  use assigned_parts, only: open_assigned_parts
  use completed_meaning, only: choose_missing_arguments, find_external_procedures
  use messages, only: is_linked, is_repeated, makes_objects, makes_functions, runs_on_avx2, runs_on_fma, runs_on_arm64, &
                      keeps_sums, lacks_signed_zeros, has_free_quotients, keeps_products
  use processor, only: keeps_distance, has_avx2, has_fma, has_free_sums, has_free_zeros, rounds_products, inverts_divisors, is_arm64
  use assembly_calls, only: write_assembly_calls
  use c_calls, only: write_c_calls, write_functions
  use fortran_output, only: write_program, has_main
  implicit none
  external :: put_byte
  integer :: i
  call open_front_end()
  call open_meaning()
  call open_values()
  call read_program()
  call open_stored_library()
  call read_stored_library(spelling)
  call find_meaning(1)
  call find_external_procedures()
  call choose_missing_arguments()
  if (is_repeated) stop 0
  call open_defined_transfer()
  call open_assigned_parts()
  call open_code(code)
  call open_data()
  makes_object = makes_objects
  keeps_distance = .not. makes_objects
  has_avx2 = runs_on_avx2
  has_fma = runs_on_fma
  is_arm64 = runs_on_arm64
  has_free_sums = .not. keeps_sums
  has_free_zeros = lacks_signed_zeros
  inverts_divisors = has_free_quotients
  rounds_products = keeps_products
  call open_a2()
  call write_program(1)
  if (makes_functions) then
    a2_text%length = 0
    call write_functions(a2_text)
  else if (makes_objects) then
    call note_fixed_data(constants, spelling%count)
    call write_a2(code, spelling)
    call write_a2(constants, spelling)
  else
    call write_program_text()
  end if
  if (.not. makes_functions) call close_a2()
  do i = 1, a2_text%length
    call put_byte(ichar(a2_text%c(i)))
  end do

contains

  subroutine write_program_text()
    call place_empty_data(constants, spelling)         ! not those of the library, whose text is already written
    call add_stored_data(constants)
    call note_fixed_data(constants, spelling%count)
    call write_a2(code, spelling)
    call add_stored_procedures(a2_text)
    if (is_linked) then
      call write_c_calls(a2_text, has_main)
    else
      call write_assembly_calls(a2_text)
    end if
    call write_a2(constants, spelling)
  end subroutine write_program_text

end program fortran_to_a2
