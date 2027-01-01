! Calls between the program and libraries, by the C calling convention of Linux on x86-64 or that of ARM64, if the first line has links(c).
!
! A bridge is called like a procedure of ffc and calls a C function: an external procedure, or a pointer whose address stands where an
! internal procedure gets the local memory around it. A twin of a procedure is what C calls. A procedure without bind(c) gets
! its arguments as from gfortran: addresses, and behind all arguments the lengths of the texts.
! t7 = frame. Below it stand the values for the registers of C, and in a bridge t5 = the values that C expects on the stack.
! On ARM64 only object files can be linked, and object_writer.f90 finds what c_address needs.
module c_calls
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_text, put_byte_to, put_decimal, put_hexadecimal, put_buffer
  use names, only: put_name, enter_name, enter_text
  use fortran_tokens, only: spelling, source_text
  use messages, only: reject
  use symbols, only: symbol, scope, entry, types, is_procedure_kind, s_component, b_integer, b_logical, b_real, b_complex, &
                     b_character, b_derived, b_any, global_scope, find_in
  use references, only: interface_of
  use stored_library, only: forget_stored_unit
  use used_procedures, only: is_reachable, is_needed_by_start
  use ir, only: t_none, t_f32, t_f64, o_data, o_zeros, o_end_data, type_bytes, add_operation, code_list, operation, open_code, &
                o_call, o_procedure, o_procedure_address, o_multiply, o_add, o_one_rounding, &
                o_multiply_high
  use data_image, only: constants
  use fortran_layout, only: has_no_label, is_elsewhere
  use messages, only: makes_objects, is_linked, has_wide_functions, has_exact_functions, runs_on_fma
  use a2_lines, only: a2_text
  use a2_output, only: declare_name
  use fortran_layout, only: bytes_of, c_name, box_bytes, passing_of, result_form, is_value_type, is_wide, is_box, is_internal, &
                            f_none, f_value, f_box, f_text, f_raw_text, f_closure, f_address, name_of_text, ir_type
  use a2_lines, only: foreign_rows
  use c_data, only: write_commons, write_c_data, data_count
  use messages, only: runs_on_arm64, runs_on_macos, makes_functions
  use arm64_calls, only: arm64_access, open_for_c, close_for_c, before_c, behind_c, write_arm64_power, write_arm64_rare, &
                         extend_from_c
  use assembly_calls, only: line, with_number, end_line, outside, calls, is_inside
  implicit none
  private
  public :: find_shape, find_twin, note_root, root, roots, write_object_calls, write_functions
  public :: open_c_calls, take_written_functions, note_shape, add_shape, name_shape, note_pointer, note_twin, note_export, &
      exported, &
               exports, has_numbers_in_registers, find_wide_form, find_fast_form, is_fused_operation, &
               is_high_product, call_fast_functions, &
                   is_called_by_c, &
            write_c_calls
  public :: wanted_name, wanted, given_name, given

  integer, parameter :: limit = 5000
  integer :: bridge_of(limit), bridge_name(limit), bridges       ! to the C address of a pointer: interface, name
  logical :: is_bridge_needed(limit)
  integer :: twin_of(limit), twin_name(limit), twin_link(limit), twins   ! link: data with the local memory around it, 0: none
  integer :: export_of(limit)
  integer :: exported(limit), exports                ! names of procedures with bind(c)
  integer :: export_name(limit)                      ! for C, 0: that of the procedure and _
  integer :: wanted_name(limit), wanted              ! procedures without bind(c) that C calls, -1: C may call all of them
  integer :: given_name(20*limit), given             ! data that files of C define
  integer :: shape_of(limit), shape_first(limit), shapes         ! calls of procedures of which only the name is known
  integer :: shape_procedure(limit)                  ! that has a bridge for each further shape, otherwise 0
  integer :: direct_of(limit), directs = 0           ! procedures that other object files of ffc can call
  integer, allocatable :: root(:)                    ! names that other object files can use
  integer :: roots = 0
  logical :: has_all_functions = .false.
  type(buffer) :: shape_text                         ! for each argument a: address, t: text, p: procedure. Then a blank

  integer, parameter :: c_integer = 1, c_real = 2, c_upper = 3          ! classes of 8 bytes. c_upper: of the register before it
  integer :: jumps = 0                               ! labels c_missing_N
  integer :: parts, part_class(4)                    ! of a value, 0: in memory
  integer(int64) :: part_bytes                       ! of each part
  integer :: integers, reals                         ! registers that are in use
  integer(int64) :: stacked                          ! bytes of the stack that are in use
  integer(int64) :: word_bytes = 8                   ! of the next argument, if the stack is packed
  logical :: is_packed                               ! arguments on the stack take only their own bytes
  integer :: integer_registers = 6
  integer(int64) :: real_count, real_bytes           ! of a value on ARM64 that has only reals of one kind
  integer(int64) :: extra                            ! lowest memory of the frame that is in use
  integer(int64) :: link_area = 0                    ! of the memory around an internal procedure
  integer(int64) :: integer_area = -48, real_area = -112, result_area = -128
  logical :: has_address_for_result = .false.        ! in x8 of ARM64
  logical :: has_upper(8)                            ! the register for reals has a number with 16 bytes
  integer(int64) :: first_on_stack = 40              ! from C, seen from t7: behind four registers and the address for the return
  type(buffer) :: long_name
  type(buffer) :: rows                               ! names for the object file

  ! The exact functions of the library that linked programs take from fortrt_fast and fortrt_special instead
  integer, parameter :: functions = 36, real_functions = 31  ! then two with an order, one of complex numbers, two with many orders
  character(len=31), parameter :: library_function(functions) = [ &
    'ffc_rt_elementary.exp_r4       ', 'ffc_rt_elementary.log_r4       ', 'ffc_rt_elementary.sin_r4       ', &
    'ffc_rt_elementary.cos_r4       ', 'ffc_rt_elementary.power_r4_r4  ', 'ffc_rt_elementary.exp_r8       ', &
    'ffc_rt_elementary.log_r8       ', 'ffc_rt_elementary.sin_r8       ', 'ffc_rt_elementary.cos_r8       ', &
    'ffc_rt_elementary.power_r8_r8  ', 'ffc_rt_mathematics.tan_r8      ', 'ffc_rt_mathematics.asin_r8     ', &
    'ffc_rt_mathematics.acos_r8     ', 'ffc_rt_mathematics.atan_r8     ', 'ffc_rt_mathematics.atan2_r8    ', &
    'ffc_rt_mathematics.sinh_r8     ', 'ffc_rt_mathematics.cosh_r8     ', 'ffc_rt_mathematics.tanh_r8     ', &
    'ffc_rt_mathematics.asinh_r8    ', 'ffc_rt_mathematics.acosh_r8    ', 'ffc_rt_mathematics.atanh_r8    ', &
    'ffc_rt_mathematics.log10_r8    ', 'ffc_rt_mathematics.hypot_r8    ', 'ffc_rt_mathematics.gamma_r8    ', &
    'ffc_rt_mathematics.log_gamma_r8', 'ffc_rt_mathematics.erf_r8      ', 'ffc_rt_mathematics.erfc_r8     ', &
    'ffc_rt_mathematics.bessel_j0_r8', 'ffc_rt_mathematics.bessel_j1_r8', 'ffc_rt_mathematics.bessel_y0_r8', &
    'ffc_rt_mathematics.bessel_y1_r8', 'ffc_rt_mathematics.bessel_jn_i8', 'ffc_rt_mathematics.bessel_yn_i8', &
    'ffc_rt_complex.power_c8_c8     ', 'ffc_rt_mathematics.bessel_jn_ns', 'ffc_rt_mathematics.bessel_yn_ns']
  character(len=20), parameter :: single_label(real_functions) = [ &
    'fortrt.expf.single  ', 'fortrt.logf.single  ', 'fortrt.sinf.single  ', 'fortrt.cosf.single  ', 'fortrt.powf.single  ', &
    'fortrt.exp.single   ', 'fortrt.log.single   ', 'fortrt.sin.single   ', 'fortrt.cos.single   ', 'fortrt.pow.single   ', &
    'fortrt.tan.single   ', 'fortrt.asin.single  ', 'fortrt.acos.single  ', 'fortrt.atan.single  ', 'fortrt.atan2.single ', &
    'fortrt.sinh.single  ', 'fortrt.cosh.single  ', 'fortrt.tanh.single  ', 'fortrt.asinh.single ', 'fortrt.acosh.single ', &
    'fortrt.atanh.single ', 'fortrt.log10.single ', 'fortrt.hypot.single ', 'fortrt.tgamma.single', 'fortrt.lgamma.single', &
    'fortrt.erf.single   ', 'fortrt.erfc.single  ', 'fortrt.j0.single    ', 'fortrt.j1.single    ', 'fortrt.y0.single    ', &
    'fortrt.y1.single    ']
  integer :: function_name(functions)
  integer, parameter :: wide_functions = 10          ! the first ones have a form for 32 bytes of numbers
  character(len=32), parameter :: wide_label(wide_functions) = [ &
    'ffc_rt_elementary.exp_r4.wide   ', 'ffc_rt_elementary.log_r4.wide   ', 'ffc_rt_elementary.sin_r4.wide   ', &
    'ffc_rt_elementary.cos_r4.wide   ', 'ffc_rt_elementary.power_r4.wide ', 'ffc_rt_elementary.exp_r8.wide   ', &
    'ffc_rt_elementary.log_r8.wide   ', 'ffc_rt_elementary.sin_r8.wide   ', 'ffc_rt_elementary.cos_r8.wide   ', &
    'ffc_rt_elementary.power_r8.wide ']
  character(len=27), parameter :: lanes_label(wide_functions + 5) = [ & ! the last ones for -O3
    'ffc_rt_lanes.exp_r4        ', 'ffc_rt_lanes.log_r4        ', 'ffc_rt_lanes.sin_r4        ', &
    'ffc_rt_lanes.cos_r4        ', 'ffc_rt_lanes.power_r4      ', 'ffc_rt_lanes.exp_r8        ', &
    'ffc_rt_lanes.log_r8        ', 'ffc_rt_lanes.sin_r8        ', 'ffc_rt_lanes.cos_r8        ', &
    'ffc_rt_lanes.power_r8      ', 'ffc_rt_short_lanes.exp_r4  ', 'ffc_rt_short_lanes.log_r4  ', &
    'ffc_rt_short_lanes.sin_r4  ', 'ffc_rt_short_lanes.cos_r4  ', 'ffc_rt_short_lanes.power_r4']
  integer :: wide_name(wide_functions), single_name(real_functions)
  logical :: single_is_used(real_functions)
  logical :: wide_is_used(wide_functions)
  logical :: has_names = .false.
  ! Those of the modules fortrt_fast and fortrt_special. The ones of fortrt_fast stand in place of their calls if products
  ! and sums have one rounding.
  ! Each that is listed here calls the exact function for rare arguments
  integer, parameter :: rare_functions = 27, rare_with_64_bits = 20            ! behind these those of fortrt_short
  integer, parameter :: rare_function(rare_functions) = [6, 7, 8, 9, 11, 15, 16, 17, 19, 20, 21, 22, 23, 10, &
    1, 2, 3, 4, 5, 27, 11, 22, 19, 20, 21, 15, 23]   ! in library_function, or the one for real64 there
  integer, parameter :: fast_function(functions) = [6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 26, 10, &
    1, 2, 3, 4, 5, 27, 24, 25, 28, 29, 30, 31, 32, 33, 34, 35, 36]
  character(len=27), parameter :: fast_label(functions) = [ &
    'ffc_rt_fast.exp_r8         ', 'ffc_rt_fast.log_r8         ', 'ffc_rt_fast.sin_r8         ', 'ffc_rt_fast.cos_r8         ', &
    'ffc_rt_fast.tan_r8         ', 'ffc_rt_fast.asin_r8        ', 'ffc_rt_fast.acos_r8        ', 'ffc_rt_fast.atan_r8        ', &
    'ffc_rt_fast.atan2_r8       ', 'ffc_rt_fast.sinh_r8        ', 'ffc_rt_fast.cosh_r8        ', 'ffc_rt_fast.tanh_r8        ', &
    'ffc_rt_fast.asinh_r8       ', 'ffc_rt_fast.acosh_r8       ', 'ffc_rt_fast.atanh_r8       ', 'ffc_rt_fast.log10_r8       ', &
    'ffc_rt_fast.hypot_r8       ', 'ffc_rt_fast.erf_r8         ', 'ffc_rt_fast.power_r8_r8    ', &
    'ffc_rt_fast.exp_r4         ', 'ffc_rt_fast.log_r4         ', 'ffc_rt_fast.sin_r4         ', 'ffc_rt_fast.cos_r4         ', &
    'ffc_rt_fast.power_r4_r4    ', 'ffc_rt_fast.erfc_r8        ', 'ffc_rt_special.gamma_r8    ', 'ffc_rt_special.log_gamma_r8', &
    'ffc_rt_special.bessel_j0_r8', 'ffc_rt_special.bessel_j1_r8', 'ffc_rt_special.bessel_y0_r8', 'ffc_rt_special.bessel_y1_r8', &
    'ffc_rt_special.bessel_jn_i8', 'ffc_rt_special.bessel_yn_i8', &
    'ffc_rt_quick.power_c8_c8   ', 'ffc_rt_special.bessel_jn_ns', 'ffc_rt_special.bessel_yn_ns']
  ! Those of fortrt_complex. The archive has them twice, too, because they calculate with pairs of numbers
  integer, parameter :: complex_functions = 22
  character(len=26), parameter :: complex_label(complex_functions) = [ &
    'ffc_rt_complex.abs_c8     ', 'ffc_rt_complex.exp_c8     ', 'ffc_rt_complex.log_c8     ', 'ffc_rt_complex.sqrt_c8    ', &
    'ffc_rt_complex.sin_c8     ', 'ffc_rt_complex.cos_c8     ', 'ffc_rt_complex.tan_c8     ', 'ffc_rt_complex.sinh_c8    ', &
    'ffc_rt_complex.cosh_c8    ', 'ffc_rt_complex.tanh_c8    ', 'ffc_rt_complex.asin_c8    ', 'ffc_rt_complex.acos_c8    ', &
    'ffc_rt_complex.atan_c8    ', 'ffc_rt_complex.asinh_c8   ', 'ffc_rt_complex.acosh_c8   ', 'ffc_rt_complex.atanh_c8   ', &
    'ffc_rt_complex.power_c8_i8', 'ffc_rt_complex.power_c8_c8', 'ffc_rt_complex.power_c4_c4', 'ffc_rt_complex.quotient_c8', &
    'ffc_rt_complex.power_c4_i8', 'ffc_rt_complex.quotient_c4']
  integer, parameter :: short_functions = 4
  character(len=24), parameter :: short_label(short_functions) = [ &
    'ffc_rt_fast.short_exp_r4', 'ffc_rt_fast.short_log_r4', 'ffc_rt_fast.short_sin_r4', 'ffc_rt_fast.short_cos_r4']
  character(len=23), parameter :: rare_label(rare_functions) = [ &
    'ffc_rt_fast.rare_exp   ', 'ffc_rt_fast.rare_log   ', 'ffc_rt_fast.rare_sin   ', 'ffc_rt_fast.rare_cos   ', &
    'ffc_rt_fast.rare_tan   ', 'ffc_rt_fast.rare_atan2 ', 'ffc_rt_fast.rare_sinh  ', 'ffc_rt_fast.rare_cosh  ', &
    'ffc_rt_fast.rare_asinh ', 'ffc_rt_fast.rare_acosh ', 'ffc_rt_fast.rare_atanh ', 'ffc_rt_fast.rare_log10 ', &
    'ffc_rt_fast.rare_hypot ', 'ffc_rt_fast.rare_pow   ', 'ffc_rt_fast.rare_exp_r4', 'ffc_rt_fast.rare_log_r4', &
    'ffc_rt_fast.rare_sin_r4', 'ffc_rt_fast.rare_cos_r4', 'ffc_rt_fast.rare_pow_r4', 'ffc_rt_fast.rare_erfc  ', &
    'ffc_rt_short.rare_tan  ', 'ffc_rt_short.rare_log10', 'ffc_rt_short.rare_asinh', 'ffc_rt_short.rare_acosh', &
    'ffc_rt_short.rare_atanh', 'ffc_rt_short.rare_atan2', 'ffc_rt_short.rare_hypot']
  character(len=17), parameter :: rare_stub(rare_functions) = [ &
    'fortrt.exp.rare  ', 'fortrt.log.rare  ', 'fortrt.sin.rare  ', 'fortrt.cos.rare  ', 'fortrt.tan.rare  ', &
    'fortrt.atan2.rare', 'fortrt.sinh.rare ', 'fortrt.cosh.rare ', 'fortrt.asinh.rare', 'fortrt.acosh.rare', &
    'fortrt.atanh.rare', 'fortrt.log10.rare', 'fortrt.hypot.rare', 'fortrt.pow.rare  ', 'fortrt.expf.rare ', &
    'fortrt.logf.rare ', 'fortrt.sinf.rare ', 'fortrt.cosf.rare ', 'fortrt.powf.rare ', &
    'fortrt.erfc.rare ', 'fortrt.tanf.rare ', 'fortrt.logtf.rare', 'fortrt.ashf.rare ', 'fortrt.achf.rare ', &
    'fortrt.athf.rare ', 'fortrt.at2f.rare ', 'fortrt.hypf.rare ']
  ! What the stubs call, mostly the exact function
  character(len=29), parameter :: rare_target(rare_functions) = [ &
    'ffc_rt_fast.outer_exp        ', 'ffc_rt_elementary.log_r8     ', 'ffc_rt_elementary.sin_r8     ', &
    'ffc_rt_elementary.cos_r8     ', 'ffc_rt_mathematics.tan_r8    ', 'ffc_rt_mathematics.atan2_r8  ', &
    'ffc_rt_mathematics.sinh_r8   ', 'ffc_rt_mathematics.cosh_r8   ', 'ffc_rt_mathematics.asinh_r8  ', &
    'ffc_rt_mathematics.acosh_r8  ', 'ffc_rt_mathematics.atanh_r8  ', 'ffc_rt_mathematics.log10_r8  ', &
    'ffc_rt_mathematics.hypot_r8  ', 'ffc_rt_elementary.power_r8_r8', 'ffc_rt_elementary.exp_r4     ', &
    'ffc_rt_elementary.log_r4     ', 'ffc_rt_elementary.sin_r4     ', 'ffc_rt_elementary.cos_r4     ', &
    'ffc_rt_elementary.power_r4_r4', 'ffc_rt_special.outer_erfc    ', &
    'ffc_rt_short.outer_tan       ', 'ffc_rt_short.outer_log10     ', 'ffc_rt_short.outer_asinh     ', &
    'ffc_rt_short.outer_acosh     ', 'ffc_rt_short.outer_atanh     ', 'ffc_rt_short.outer_atan2     ', &
    'ffc_rt_short.outer_hypot     ']
  character(len=12), parameter :: fast_module = 'ffc_rt_fast.'
  character(len=13), parameter :: short_module = 'ffc_rt_short.'
  integer :: linked_name(functions)                  ! the function that a linked program calls
  integer :: rare_name(rare_functions), stub_name(rare_functions)
  logical :: rare_is_used(rare_functions)
  type(code_list) :: copied
  integer :: fused_r4 = 0, fused_r8 = 0, high_product = 0
  integer :: power_name(2)                           ! x**n for reals of 4 and 8 bytes

contains

  function upper_area() result(place)                ! for the upper halves of the registers: below a box or two for a result
    integer(int64) :: place
    place = result_area - 96
  end function upper_area

  function wide_form_of(i) result(k)                 ! in lanes_label
    integer, intent(in) :: i
    integer :: k
    k = i
    if (has_wide_functions .and. i <= 5) k = i + wide_functions
  end function wide_form_of

  ! Of the modules for lanes.f90, see write_single
  function has_numbers_in_registers(name) result(answer)
    integer, intent(in) :: name
    logical :: answer
    answer = is_of_module(name, 'ffc_rt_lanes.single_') .or. is_of_module(name, 'ffc_rt_short_lanes.single_')
  end function has_numbers_in_registers

  subroutine enter_function_names()
    integer :: i
    do i = 1, functions
      call enter_text(spelling, library_function(i)(1:len_trim(library_function(i))), function_name(i))
      call enter_text(spelling, fast_label(i)(1:len_trim(fast_label(i))), linked_name(fast_function(i)))
    end do
    if (has_wide_functions) then                     ! with more lanes and less exact
      do i = 1, short_functions
        call enter_text(spelling, short_label(i)(1:len_trim(short_label(i))), linked_name(i))
      end do
    end if
  end subroutine enter_function_names

  subroutine take_written_functions()                ! before the unused procedures are left out
    integer :: i
    call enter_function_names()
    if (.not. runs_on_arm64) then
      do i = 1, functions
        call forget_stored_unit(linked_name(i), runs_on_fma)
      end do
    end if
    call enter_text(spelling, 'ffc_rt_elementary.power_r4_i8', power_name(1))
    call enter_text(spelling, 'ffc_rt_elementary.power_r8_i8', power_name(2))
    call forget_stored_unit(power_name(1), .false.)
    call forget_stored_unit(power_name(2), .false.)
  end subroutine take_written_functions

  subroutine enter_all_names()
    integer :: i
    if (has_names) return
    has_names = .true.
    call enter_function_names()
    do i = 1, real_functions
      call enter_text(spelling, single_label(i)(1:len_trim(single_label(i))), single_name(i))
      single_is_used(i) = .false.
      if (i > wide_functions) cycle
      call enter_text(spelling, wide_label(i)(1:len_trim(wide_label(i))), wide_name(i))
      wide_is_used(i) = .false.
    end do
    do i = 1, rare_functions
      call enter_text(spelling, rare_label(i)(1:len_trim(rare_label(i))), rare_name(i))
      call enter_text(spelling, rare_stub(i)(1:len_trim(rare_stub(i))), stub_name(i))
      rare_is_used(i) = .false.
    end do
  end subroutine enter_all_names

  ! single: the function with its numbers in registers. No elementary function: 0. name: the form for so many lanes, 0: none
  subroutine find_wide_form(called, single, name, lanes)
    integer, intent(in) :: called
    integer, intent(out) :: single, name, lanes
    integer :: i
    single = 0
    name = 0
    lanes = 0
    if (.not. is_linked .or. has_exact_functions) return
    call enter_all_names()
    do i = 1, real_functions
      if (function_name(i) /= called) cycle
      if (runs_on_fma) return        ! see find_fast_form
      single = single_name(i)
      single_is_used(i) = .true.
      if (i > wide_functions .or. runs_on_arm64) return
      name = wide_name(i)
      lanes = 4
      if (i <= 5) lanes = 8
      wide_is_used(i) = .true.
      return
    end do
  end subroutine find_wide_form

  ! new: the function to call, form and meaning: what o_pure says of it, 0: nothing
  subroutine find_fast_form(called, new, form, meaning)
    integer, intent(in) :: called
    integer, intent(out) :: new, form, meaning
    integer :: i
    new = called
    form = 0
    meaning = 0
    if (.not. is_linked .or. has_exact_functions) return
    call enter_all_names()
    do i = 1, functions
      if (called == function_name(i)) new = linked_name(i)
    end do
    if (.not. runs_on_fma) return
    do i = 1, rare_functions
      if (called /= rare_name(i)) cycle
      form = stub_name(i)
      meaning = -3
      rare_is_used(i) = .true.
      return
    end do
    if (.not. (is_of_module(new, fast_module) .or. is_of_module(new, short_module))) return
    form = new
    meaning = -4
  end subroutine find_fast_form

  function is_of_module(name, start) result(answer)  ! start: name of the module and a dot
    integer, intent(in) :: name
    character(len=*), intent(in) :: start
    logical :: answer
    integer :: i, first
    first = spelling%first(name)
    answer = spelling%first(name + 1) - first > len(start)
    if (.not. answer) return
    do i = 1, len(start)
      if (spelling%text%c(first + i - 1) /= start(i:i)) answer = .false.
    end do
  end function is_of_module

  function calls_exact_functions(name) result(answer)            ! of a procedure of the library: for rare arguments or always
    integer, intent(in) :: name
    logical :: answer
    answer = is_of_module(name, fast_module) .or. is_of_module(name, short_module) .or. &
      is_of_module(name, 'ffc_rt_special.') .or. is_of_module(name, 'ffc_rt_quick.') .or. &
      is_of_module(name, 'ffc_rt_mathematics.') .or. is_of_module(name, 'ffc_rt_elementary.') .or. &
      is_of_module(name, 'ffc_rt_fma_') .and. .not. is_of_module(name, 'ffc_rt_fma_complex.') .or. &
      is_of_module(name, 'ffc_rt_plain_') .and. .not. is_of_module(name, 'ffc_rt_plain_complex.')
  end function calls_exact_functions

  ! In the archive with the library: the other modules call the functions of fortrt_fast too
  subroutine call_fast_functions(code)
    type(code_list), intent(inout) :: code
    type(operation) :: op
    integer :: i, k
    logical :: needs_exact
    call enter_function_names()
    call open_code(copied)
    do i = 1, code%count
      op = code%op(i)
      call add_operation(copied, op%code, op%type, op%a, op%n)
    end do
    code%count = 0
    needs_exact = .false.
    do i = 1, copied%count
      op = copied%op(i)
      if (op%code == o_procedure) needs_exact = calls_exact_functions((op%a))
      if (op%code == o_call .and. .not. needs_exact .or. op%code == o_procedure_address) then
        do k = 1, functions
          if (op%a == function_name(k)) op%a = linked_name(k)
        end do
      end if
      if (op%code == o_call) then
        if (is_fused_operation((op%a))) then
          call add_operation(code, o_multiply, op%type, 0, 0_int64)
          call add_operation(code, o_one_rounding, t_none, 0, 0_int64)
          op%code = o_add
          op%a = 0
          op%n = 0
        else if (is_high_product((op%a))) then
          op%code = o_multiply_high
          op%a = 0
          op%n = 0
        end if
      end if
      call add_operation(code, op%code, op%type, op%a, op%n)
    end do
  end subroutine call_fast_functions

  function is_high_product(called) result(answer)    ! each processor has an instruction for it
    integer, intent(in) :: called
    logical :: answer
    if (high_product == 0) call enter_text(spelling, 'ffc_rt_intrinsics.high_product_i8', high_product)
    answer = called == high_product
  end function is_high_product

  ! ieee_fma: a product and a sum with one rounding. The library has it for processors without this operation
  function is_fused_operation(called) result(answer)
    integer, intent(in) :: called
    logical :: answer
    if (fused_r8 == 0) then
      call enter_text(spelling, 'ffc_rt_ieee.ieee_fma_r4', fused_r4)
      call enter_text(spelling, 'ffc_rt_ieee.ieee_fma_r8', fused_r8)
    end if
    answer = runs_on_fma .and. (called == fused_r4 .or. called == fused_r8)
  end function is_fused_operation

  ! For each of the lowest bits of eax the exact function of that lane of ymm0, and of ymm1 if it has two arguments. For the others
  ! the lane of ymm1. Everything else stays
  subroutine write_rare(out, stub, name, has_two, is_short)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: stub, name
    logical, intent(in) :: has_two, is_short         ! short: lanes of 4 bytes
    call write_name(out, ':', stub, '')
    call line(out, 'push t7')
    call line(out, 'stack_to t7')
    call line(out, '48 81 ec 80 02 00 00 48 83 e4 e0')         ! 640 bytes at a multiple of 32
    call line(out, '89 84 24 00 02 00 00 48 89 8c 24 08 02 00 00 48 89 94 24 10 02 00 00 48 89 b4 24 18 02 00 00')
    call line(out, '48 89 bc 24 20 02 00 00 4c 89 84 24 28 02 00 00 4c 89 8c 24 30 02 00 00 4c 89 94 24 38 02 00 00')
    call line(out, '4c 89 9c 24 40 02 00 00 48 89 9c 24 48 02 00 00')    ! eax, rcx, rdx, rsi, rdi, r8 to r11, rbx
    call line(out, 'c5 fc 11 04 24 c5 fc 11 4c 24 20 c5 fc 11 54 24 40 c5 fc 11 5c 24 60')                 ! ymm0 to ymm15
    call line(out, 'c5 fc 11 a4 24 80 00 00 00 c5 fc 11 ac 24 a0 00 00 00 c5 fc 11 b4 24 c0 00 00 00')
    call line(out, 'c5 fc 11 bc 24 e0 00 00 00 c5 7c 11 84 24 00 01 00 00 c5 7c 11 8c 24 20 01 00 00')
    call line(out, 'c5 7c 11 94 24 40 01 00 00 c5 7c 11 9c 24 60 01 00 00 c5 7c 11 a4 24 80 01 00 00')
    call line(out, 'c5 7c 11 ac 24 a0 01 00 00 c5 7c 11 b4 24 c0 01 00 00 c5 7c 11 bc 24 e0 01 00 00')
    call line(out, '4c 89 a4 24 50 02 00 00 4c 89 ac 24 58 02 00 00 4c 89 b4 24 60 02 00 00')              ! r12 to r14
    call line(out, 'c7 84 24 68 02 00 00 00 00 00 00 c5 f8 77')          ! the lane = 0. vzeroupper
    call line(out, 'd1 ac 24 00 02 00 00')           ! the next bit
    if (has_two .and. is_short) call line(out, '73 26')        ! is not set: behind the call
    if (has_two .and. .not. is_short) call line(out, '73 24')
    if (.not. has_two .and. is_short) call line(out, '73 20')
    if (.not. has_two .and. .not. is_short) call line(out, '73 1f')
    call line(out, '8b 9c 24 68 02 00 00')           ! ebx = the lane
    if (is_short) then                               ! push the lanes of ymm1 and ymm0
      if (has_two) call line(out, '8b 44 9c 20 50 8b 44 9c 08 50')
      if (.not. has_two) call line(out, '8b 04 9c 50')
    else
      if (has_two) call line(out, 'ff 74 dc 20 ff 74 dc 08')
      if (.not. has_two) call line(out, 'ff 34 dc')
    end if
    call write_name(out, 'call ', name, '')
    if (has_two) call line(out, '48 83 c4 10')
    if (.not. has_two) call line(out, '48 83 c4 08')
    call line(out, '8b 9c 24 68 02 00 00')
    if (is_short) call line(out, '44 89 44 9c 20')   ! t0 in place of ymm1
    if (.not. is_short) call line(out, '4c 89 44 dc 20')
    call line(out, 'ff 84 24 68 02 00 00 83 bc 24 00 02 00 00 00')
    if (has_two .and. is_short) call line(out, '75 c0')        ! as long as there are bits
    if (has_two .and. .not. is_short) call line(out, '75 c2')
    if (.not. has_two .and. is_short) call line(out, '75 c6')
    if (.not. has_two .and. .not. is_short) call line(out, '75 c7')
    call line(out, 'c5 fc 10 44 24 20 c5 fc 10 54 24 40 c5 fc 10 5c 24 60')
    call line(out, 'c5 fc 10 a4 24 80 00 00 00 c5 fc 10 ac 24 a0 00 00 00 c5 fc 10 b4 24 c0 00 00 00')
    call line(out, 'c5 fc 10 bc 24 e0 00 00 00 c5 7c 10 84 24 00 01 00 00 c5 7c 10 8c 24 20 01 00 00')
    call line(out, 'c5 7c 10 94 24 40 01 00 00 c5 7c 10 9c 24 60 01 00 00 c5 7c 10 a4 24 80 01 00 00')
    call line(out, 'c5 7c 10 ac 24 a0 01 00 00 c5 7c 10 b4 24 c0 01 00 00 c5 7c 10 bc 24 e0 01 00 00')
    call line(out, '48 8b 8c 24 08 02 00 00 48 8b 94 24 10 02 00 00 48 8b b4 24 18 02 00 00')
    call line(out, '48 8b bc 24 20 02 00 00 4c 8b 84 24 28 02 00 00 4c 8b 8c 24 30 02 00 00 4c 8b 94 24 38 02 00 00')
    call line(out, '4c 8b 9c 24 40 02 00 00 48 8b 9c 24 48 02 00 00')
    call line(out, '4c 8b a4 24 50 02 00 00 4c 8b ac 24 58 02 00 00 4c 8b b4 24 60 02 00 00')
    call line(out, 'stack_from t7')
    call line(out, 'pop t7')
    call line(out, 'return')
  end subroutine write_rare

  subroutine write_wide_functions(out)               ! ymm0, ymm1 and the result as in C. The stack gets its alignment
    type(buffer), intent(inout) :: out
    integer :: i, name
    if (.not. has_names) return
    if (runs_on_arm64) then
      call write_arm64_wide_functions(out)
      return
    end if
    do i = 1, rare_functions
      if (.not. rare_is_used(i)) cycle
      call enter_text(spelling, rare_target(i)(1:len_trim(rare_target(i))), name)
      call write_rare(out, stub_name(i), name, has_two_numbers(rare_function(i)), is_for_short(i))
    end do
    do i = 1, real_functions
      if (.not. single_is_used(i)) cycle
      call write_name(out, ':', single_name(i), '')
      if (i < 24 .or. i == 26 .or. i == 27) then     ! lanes.f90 has it
        call line(out, 'address t0 ffc_memory')
        call line(out, '41 83 78 18 02 75 05')       ! cmp [t0 + 18], 2, see vector_state. jne
        call write_single_jump(out, i)
      end if
      if (has_two_numbers(i)) call line(out, '48 83 ec 08 f2 0f 11 0c 24')         ! push xmm1 and xmm0
      call line(out, '48 83 ec 08 f2 0f 11 04 24')
      call write_name(out, 'call ', linked_name(i), '')
      call line(out, '66 49 0f 6e c0')               ! xmm0 from t0
      if (has_two_numbers(i)) call line(out, '48 83 c4 10')
      if (.not. has_two_numbers(i)) call line(out, '48 83 c4 08')
      call line(out, 'return')
    end do
    do i = 1, wide_functions
      if (.not. wide_is_used(i)) cycle
      call write_name(out, ':', wide_name(i), '')
      call line(out, 'push t7')
      call line(out, 'stack_to t7')
      call line(out, '48 83 ec 40 c4 c1 7c 11 47 c0')                ! sub rsp, 64. vmovups [r15 - 64], ymm0
      if (has_two_numbers(i)) call line(out, 'c4 c1 7c 11 4f e0 49 8d 47 e0 50')   ! the same for ymm1, and its address for the stack
      call line(out, '49 8d 47 c0 50')               ! the address of the first numbers
      call put_text(out, 'call ')
      call put_text(out, lanes_label(wide_form_of(i))(1:len_trim(lanes_label(wide_form_of(i)))))
      call line(out, '')
      call line(out, 'c4 c1 7c 10 47 c0')            ! vmovups ymm0, [r15 - 64]
      call line(out, 'stack_from t7')
      call line(out, 'pop t7')
      call line(out, 'return')
    end do
  end subroutine write_wide_functions

  subroutine write_single_jump(out, i)               ! to the function of lanes.f90: numbers and result stay in registers
    type(buffer), intent(inout) :: out
    integer, intent(in) :: i
    integer :: k, first, last
    call put_text(out, 'jump ffc_rt_')
    if (has_wide_functions .and. i <= 5) call put_text(out, 'short_')
    call put_text(out, 'lanes.single_')
    first = index(library_function(i), '.') + 1
    last = len_trim(library_function(i))
    if (i == 5 .or. i == 10) last = last - 3         ! power_r8_r8 is power_r8 there
    do k = first, last
      call put_byte_to(out, ichar(library_function(i)(k:k)))
    end do
    call line(out, '')
  end subroutine write_single_jump

  subroutine write_arm64_wide_functions(out)         ! numbers in d0, d1 or v0, v1, as in C
    type(buffer), intent(inout) :: out
    integer :: i
    do i = 1, rare_functions
      if (.not. rare_is_used(i)) cycle
      call write_name(out, ':', stub_name(i), '')
      call write_arm64_rare(out, rare_target(i)(1:len_trim(rare_target(i))), is_for_short(i))
    end do
  end subroutine write_arm64_wide_functions

  function is_for_short(i) result(answer)            ! rare function i has lanes of 4 bytes
    integer, intent(in) :: i
    logical :: answer
    answer = rare_function(i) <= 5 .or. i > rare_with_64_bits
  end function is_for_short

  function has_two_numbers(i) result(answer)
    integer, intent(in) :: i
    logical :: answer
    answer = i == 5 .or. i == 10 .or. i == 15 .or. i == 23
  end function has_two_numbers

  subroutine write_chosen_functions(out)             ! their arguments are values on the stack, the first one at the top
    type(buffer), intent(inout) :: out
    integer :: i, name
    if (.not. runs_on_arm64) then
      do i = 1, functions
        if (.not. has_all_functions) then
          if (.not. is_reachable(linked_name(i))) cycle
        end if
        call write_name(out, ':', linked_name(i), '')
        call write_choice(out, linked_name(i))
      end do
      do i = 1, short_functions
        call enter_text(spelling, short_label(i)(1:len_trim(short_label(i))), name)
        if (.not. has_all_functions) cycle
        call write_name(out, ':', name, '')
        call write_choice(out, name)
      end do
      do i = 1, complex_functions
        if (.not. has_all_functions) cycle
        call enter_text(spelling, complex_label(i)(1:len_trim(complex_label(i))), name)
        call write_name(out, ':', name, '')
        call write_choice(out, name)
      end do
    end if
    do i = 1, 2
      if (.not. has_all_functions) then
        if (.not. is_reachable(power_name(i))) cycle
      end if
      call write_power(out, power_name(i), i == 1)
    end do
  end subroutine write_chosen_functions

  ! The archive has fortrt_fast and fortrt_special twice, for processors with FMA and without, see make_command.f90. Both give the same
  ! bits. The arguments stay where they are
  subroutine write_choice(out, name)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: name
    call line(out, 'address t0 ffc_memory')
    call line(out, '41 83 78 18 02 75 05')           ! cmp [t0 + 18], 2, see vector_state. jne
    call write_jump(out, 'jump ffc_rt_fma_', name)
    call line(out, 'call vector_state')
    call line(out, '83 f8 02 75 05')                 ! cmp eax, 2. jne: behind the first jump
    call write_jump(out, 'jump ffc_rt_fma_', name)
    call write_jump(out, 'jump ffc_rt_plain_', name)
  end subroutine write_choice

  subroutine write_jump(out, start, name)            ! start: with another beginning than ffc_rt_
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: start
    integer, intent(in) :: name
    integer :: i
    call put_text(out, start)
    do i = spelling%first(name) + 7, spelling%first(name + 1) - 1
      call put_byte_to(out, ichar(spelling%text%c(i)))
    end do
    call line(out, '')
  end subroutine write_jump

  ! x**n by squares, with the rounding of libgcc, which gfortran calls for it. The library rounds correctly, but takes 50 times as long
  subroutine write_power(out, name, is_short)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: name
    logical, intent(in) :: is_short
    call write_name(out, ':', name, '')
    if (runs_on_arm64) then
      call write_arm64_power(out, is_short)
      return
    end if
    call line(out, '48 8b 44 24 10')                 ! rax and rcx: n
    call line(out, '48 89 c1')
    if (is_short) then
      call line(out, 'f3 0f 10 44 24 08')            ! xmm0: x
      call line(out, 'ba 00 00 80 3f')               ! edx and xmm1: 1.0
      call line(out, '66 0f 6e ca')
    else
      call line(out, 'f2 0f 10 44 24 08')
      call line(out, 'ba 00 00 f0 3f 48 c1 e2 20')
      call line(out, '66 48 0f 6e ca')
    end if
    call line(out, '48 85 c0 79 03 48 f7 d8')        ! rax = abs(rax)
    call line(out, 'a8 01 74 04')                    ! the last bit is 0: behind the next product
    if (is_short) call line(out, 'f3 0f 59 c8')      ! xmm1 = xmm1*xmm0
    if (.not. is_short) call line(out, 'f2 0f 59 c8')
    call line(out, '48 d1 e8 74 06')                 ! rax = rax/2, 0: behind the loop
    if (is_short) call line(out, 'f3 0f 59 c0')      ! xmm0 = xmm0*xmm0
    if (.not. is_short) call line(out, 'f2 0f 59 c0')
    call line(out, 'eb ed 48 85 c9')                 ! to the test of the bit. n < 0: xmm1 = 1/xmm1
    if (is_short) then
      call line(out, '79 2a 66 0f 6e c2 f3 0f 5e c1 0f 28 c8')
      call line(out, '66 0f 7e c0 01 c0 75 17')      ! 0, as abs(x)**abs(n) was too large: once more with xmm0 = 1/x
      call line(out, '66 0f 6e ca 0f 28 c1 f3 0f 5e 44 24 08 48 89 c8 48 f7 d8 31 c9 eb be')
      call line(out, '66 41 0f 7e c8')               ! t0 = xmm1
    else
      call line(out, '79 30 66 48 0f 6e c2 f2 0f 5e c1 66 0f 28 c8')
      call line(out, '66 48 0f 7e c0 48 01 c0 75 19')
      call line(out, '66 48 0f 6e ca f2 0f 10 c1 f2 0f 5e 44 24 08 48 89 c8 48 f7 d8 31 c9 eb b8')
      call line(out, '66 49 0f 7e c8')
    end if
    call line(out, 'return')
  end subroutine write_power

  subroutine write_functions(out)                    ! all of them, for the archive with the library
    type(buffer), intent(inout) :: out
    integer :: i, name
    has_all_functions = .true.
    call open_buffer(rows, 10000)
    call take_written_functions()
    call write_chosen_functions(out)
    if (.not. runs_on_arm64) then
      do i = 1, functions
        call declare_name('.global ', spelling, linked_name(i))
      end do
      do i = 1, short_functions
        call enter_text(spelling, short_label(i)(1:len_trim(short_label(i))), name)
        call declare_name('.global ', spelling, name)
      end do
      do i = 1, complex_functions
        call enter_text(spelling, complex_label(i)(1:len_trim(complex_label(i))), name)
        call declare_name('.global ', spelling, name)
      end do
    end if
    call declare_name('.global ', spelling, power_name(1))
    call declare_name('.global ', spelling, power_name(2))
    call line(out, ':c_names')
    call put_buffer(out, rows)
    call line(out, '00')
  end subroutine write_functions

  subroutine note_root(name)
    integer, intent(in) :: name
    integer, allocatable :: larger(:)
    integer :: i
    if (.not. allocated(root)) allocate (root(1000))
    if (roots == size(root)) then
      allocate (larger(2*roots))
      do i = 1, roots
        larger(i) = root(i)
      end do
      call move_alloc(larger, root)
    end if
    roots = roots + 1
    root(roots) = name
  end subroutine note_root

  subroutine open_c_calls()
    bridges = 0
    twins = 0
    exports = 0
    shapes = 0
    call read_names(' exports(', wanted_name, wanted)
    call read_names(' data(', given_name, given)
    if (makes_objects) wanted = -1
    is_packed = runs_on_macos
    if (runs_on_arm64) then
      if (is_linked .and. .not. (makes_objects .or. makes_functions)) call reject(0, 'on ARM64 only object files can have links(c)')
      integer_registers = 8
      integer_area = -72                             ! behind the eight values stands the address of a result in memory
      real_area = -136
      result_area = -168
      first_on_stack = 160
    end if
    call open_buffer(shape_text, 10000)
    call open_buffer(rows, 10000)
  end subroutine open_c_calls

  subroutine read_names(start, name, count)          ! after start in the first line, such as exports(NAME,NAME) or exports(*)
    character(len=*), intent(in) :: start
    integer, intent(out) :: name(:), count           ! -1: *
    character(len=1) :: text(100)
    integer :: i, n
    count = 0
    n = 0                                            ! characters of start, and then of a name
    i = 0
    do while (n < len(start) .and. i < source_text%length)
      i = i + 1
      if (source_text%c(i) == achar(10)) return
      if (source_text%c(i) /= start(n + 1:n + 1)) n = 0
      if (source_text%c(i) == start(n + 1:n + 1)) n = n + 1
    end do
    n = 0
    do while (i < source_text%length)
      i = i + 1
      if (source_text%c(i) == achar(10)) return
      if (source_text%c(i) == '*') then
        count = -1
        return
      end if
      if (source_text%c(i) == ',' .or. source_text%c(i) == ')') then
        if (count == size(name)) call reject(0, 'too many names of C')
        count = count + 1
        call enter_name(spelling, text(1:n), name(count))
        if (source_text%c(i) == ')') return
        n = 0
      else if (n < size(text)) then
        n = n + 1
        text(n) = source_text%c(i)
      end if
    end do
  end subroutine read_names

  function is_called_by_c(s) result(answer)          ! an external procedure without bind(c)
    integer, intent(in) :: s
    logical :: answer
    integer :: i, e
    answer = .false.
    if (wanted == 0) return
    if (symbol(s)%name == 0 .or. .not. is_procedure_kind(s)) return
    e = find_in(global_scope, symbol(s)%name)
    if (e == 0) return
    if (entry(e)%symbol /= s) return
    answer = wanted < 0
    do i = 1, wanted
      if (wanted_name(i) == symbol(s)%name) answer = .true.
    end do
  end function is_called_by_c

  ! ------ What the program needs

  subroutine note_shape(name)                        ! the arguments follow
    integer, intent(in) :: name
    if (shapes == limit) call reject(0, 'too many external procedures')
    shapes = shapes + 1
    shape_of(shapes) = name
    shape_procedure(shapes) = 0
    shape_first(shapes) = shape_text%length + 1
    call put_text(shape_text, ' ')
  end subroutine note_shape

  subroutine add_shape(letter)
    character(len=1), intent(in) :: letter
    shape_text%c(shape_text%length) = letter
    call put_text(shape_text, ' ')
  end subroutine add_shape

  subroutine note_pointer(p, name)                   ! p: its interface, 0: not known, -d: not known, but calls of d show it
    integer, intent(in) :: p
    integer, intent(out) :: name
    integer :: i
    do i = 1, bridges
      name = bridge_name(i)
      if (bridge_of(i) == p) return
    end do
    if (bridges == limit) call reject(symbol(p)%token, 'too many pointers to procedures of C')
    bridges = bridges + 1
    if (p > 0) call name_of_text('.pointer.', symbol(p)%name, p, name)
    if (p == 0) call name_of_text('.pointer', symbol(1)%name, 0, name)
    if (p < 0) call name_of_text('.pointer_like.', symbol(-p)%name, -p, name)
    bridge_of(bridges) = p
    bridge_name(bridges) = name
    is_bridge_needed(bridges) = .false.
  end subroutine note_pointer

  subroutine note_twin(s, name, link)                ! name: of the procedure that gets addresses
    integer, intent(in) :: s, name
    integer, intent(out) :: link
    integer :: i
    do i = 1, twins
      link = twin_link(i)
      if (twin_name(i) == name) return
    end do
    link = 0
    if (.not. has_plain_arguments(s)) return
    if (is_internal(s)) then
      call name_of_text('.link.', symbol(s)%name, s, link)
      call add_operation(constants, o_data, t_none, link, 8_int64)
      call add_operation(constants, o_zeros, t_none, 0, 8_int64)
      call add_operation(constants, o_end_data, t_none, 0, 0_int64)
    end if
    if (twins == limit) call reject(symbol(s)%token, 'too many procedures for C')
    twins = twins + 1
    twin_of(twins) = s
    twin_name(twins) = name
    twin_link(twins) = link
  end subroutine note_twin

  subroutine find_twin(name, twin)                   ! the name of the twin of a procedure with this name, 0: it has none
    integer, intent(in) :: name
    integer, intent(out) :: twin
    integer :: i
    twin = 0
    do i = 1, twins
      if (twin_name(i) /= name) cycle
      call open_buffer(long_name, 100)
      call put_name(long_name, spelling, name)
      call put_text(long_name, '.twin')
      call enter_name(spelling, long_name%c(1:long_name%length), twin)
      return
    end do
  end subroutine find_twin

  subroutine note_export(s)
    integer, intent(in) :: s
    integer :: link
    if (is_internal(s)) return                       ! C cannot know its name
    if (has_no_label(s)) return
    if (makes_objects) then
      if (directs == limit) call reject(symbol(s)%token, 'too many external procedures')
      directs = directs + 1
      direct_of(directs) = s
      call note_root(int(symbol(s)%place))
    end if
    if (.not. has_plain_arguments(s)) return
    if (exports == limit) call reject(symbol(s)%token, 'too many procedures for C')
    exports = exports + 1
    exported(exports) = int(symbol(s)%place)
    export_name(exports) = c_name(s)
    export_of(exports) = s
    call note_twin(s, int(symbol(s)%place), link)
  end subroutine note_export

  ! ------ Classes of values

  subroutine find_parts(type)
    integer, intent(in) :: type
    integer(int64) :: bytes
    bytes = bytes_of(type)
    parts = 0
    part_bytes = 8
    if (runs_on_arm64) then
      call find_arm64_parts(type)
      return
    end if
    part_class(1) = c_real
    part_class(2) = c_real
    if (bytes <= 0 .or. bytes > 16) return
    if (is_long(type)) return
    parts = int((bytes + 7)/8)
    if (is_wide(type) .and. types(type)%base == b_real) then
      part_class(2) = c_upper
      return
    end if
    call mark_parts(type, 0_int64)
  end subroutine find_parts

  ! One to four reals of one kind have a register each. Others with up to 16 bytes come in registers for integers
  subroutine find_arm64_parts(type)
    integer, intent(in) :: type
    integer(int64) :: bytes
    integer :: i
    bytes = bytes_of(type)
    if (is_wide(type) .and. types(type)%kind == 16 .and. types(type)%base == b_real) then
      parts = 2
      part_class(1) = c_real
      part_class(2) = c_upper
      return
    end if
    if (types(type)%kind == 16 .and. types(type)%base == b_complex) then
      parts = 4
      do i = 1, 3, 2
        part_class(i) = c_real
        part_class(i + 1) = c_upper
      end do
      return
    end if
    real_count = 0
    real_bytes = 0
    call count_reals(type, 1_int64)
    if (real_count > 0 .and. real_count <= 4) then
      parts = int(real_count)
      part_bytes = real_bytes
      do i = 1, parts
        part_class(i) = c_real
      end do
    else if (bytes > 0 .and. bytes <= 16) then
      parts = int((bytes + 7)/8)
      part_class(1) = c_integer
      part_class(2) = c_integer
    end if
  end subroutine find_arm64_parts

  recursive subroutine count_reals(type, times)      ! real_count becomes too large if there is anything else
    integer, intent(in) :: type
    integer(int64), intent(in) :: times
    integer(int64), parameter :: too_many = 1000
    integer :: e, c, base
    integer(int64) :: bytes
    base = types(type)%base
    if ((base == b_real .or. base == b_complex) .and. (types(type)%kind == 4 .or. types(type)%kind == 8)) then
      bytes = types(type)%kind
      if (real_count == 0) real_bytes = bytes
      if (real_bytes /= bytes) real_count = too_many
      real_count = real_count + times
      if (base == b_complex) real_count = real_count + times
      return
    end if
    if (base /= b_derived) real_count = too_many
    if (base /= b_derived) return
    if (symbol(types(type)%symbol)%token == 0) real_count = too_many
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e > 0 .and. real_count < too_many)
      c = entry(e)%symbol
      e = entry(e)%next
      if (symbol(c)%kind /= s_component) cycle
      if (is_box(c) .or. symbol(c)%is_procedure) then
        real_count = too_many
      else if (symbol(c)%elements > 0) then
        call count_reals(symbol(c)%type, times*symbol(c)%elements)
      end if
    end do
  end subroutine count_reals

  recursive function is_long(type) result(answer)     ! has a long double of C: in memory at 16 bytes, as a result in st0 and st1
    integer, intent(in) :: type
    logical :: answer
    integer :: e, c
    answer = .false.
    if (runs_on_arm64) return                        ! none of its systems has such numbers in C
    answer = types(type)%kind == 10 .and. (types(type)%base == b_real .or. types(type)%base == b_complex)
    if (types(type)%base /= b_derived) return
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e > 0 .and. .not. answer)
      c = entry(e)%symbol
      e = entry(e)%next
      if (symbol(c)%kind /= s_component) cycle
      if (.not. is_box(c) .and. .not. symbol(c)%is_procedure) answer = is_long(symbol(c)%type)
    end do
  end function is_long

  function is_long_result(type) result(answer)
    integer, intent(in) :: type
    logical :: answer
    answer = .false.
    if (is_long(type)) answer = bytes_of(type) == 16 .or. types(type)%base == b_complex
  end function is_long_result

  subroutine mark_part(place)
    integer(int64), intent(in) :: place
    part_class(int(place/8) + 1) = c_integer
  end subroutine mark_part

  recursive subroutine mark_parts(type, place)
    integer, intent(in) :: type
    integer(int64), intent(in) :: place
    integer :: e, c, base
    integer(int64) :: i
    base = types(type)%base
    if (base == b_integer .or. base == b_logical .or. base == b_character) call mark_part(place)
    if (base /= b_derived) return
    if (symbol(types(type)%symbol)%token == 0) call mark_part(place)
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e > 0)
      c = entry(e)%symbol
      e = entry(e)%next
      if (symbol(c)%kind /= s_component) cycle
      if (is_box(c) .or. symbol(c)%is_procedure) then
        call mark_part(place + symbol(c)%place)
      else
        do i = 0, symbol(c)%elements - 1
          call mark_parts(symbol(c)%type, place + symbol(c)%place + i*bytes_of(symbol(c)%type))
        end do
      end if
    end do
  end subroutine mark_parts

  function fits() result(answer)                     ! the value into the registers that are left
    logical :: answer
    integer :: i, more_integers, more_reals
    more_integers = 0
    more_reals = 0
    do i = 1, parts
      if (part_class(i) == c_integer) more_integers = more_integers + 1
      if (part_class(i) == c_real) more_reals = more_reals + 1
    end do
    answer = parts > 0 .and. integers + more_integers <= integer_registers .and. reals + more_reals <= 8
  end function fits

  ! Whether C and gfortran can call s, or s stands for a procedure of them. An array or object with a descriptor has another one there
  function is_letter_result(s) result(answer)        ! of a function with bind(c): a value for C, but a box here
    integer, intent(in) :: s
    logical :: answer
    integer :: r
    answer = .false.
    if (symbol(s)%type == 0 .or. c_name(s) == 0) return
    r = symbol(s)%result
    if (r > 0) then
      if (symbol(r)%is_allocatable .or. symbol(r)%is_pointer .or. symbol(r)%rank /= 0) return
    end if
    if (types(symbol(s)%type)%base == b_character) answer = types(symbol(s)%type)%length == 1 .and. types(symbol(s)%type)%kind == 1
  end function is_letter_result

  function has_plain_arguments(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    integer :: e, d, i, form
    answer = result_form(s) /= f_box .or. is_letter_result(s)
    if (symbol(s)%arguments <= 0) return
    e = scope(symbol(s)%inner)%first
    do i = 1, symbol(s)%arguments
      d = entry(e)%symbol
      e = entry(e)%next
      form = passing_of(d, .false.)
      if (form == f_closure .and. symbol(d)%is_pointer) answer = .false.
      if (form /= f_box) cycle
      if (types(symbol(d)%type)%is_class) answer = .false.
      if (types(symbol(d)%type)%base == b_any .and. symbol(d)%rank == 0) cycle
      if (c_name(s) == 0) answer = .false.
    end do
  end function has_plain_arguments

  function value_class(type) result(class)           ! of a value that has one
    integer, intent(in) :: type
    integer :: class
    class = c_integer
    if (types(type)%base == b_real) class = c_real
  end function value_class

  ! ------ Bytes that A2 has no words for

  subroutine with_bytes(out, text, number)           ! behind them a number of 4 bytes
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: text
    integer(int64), intent(in) :: number
    integer :: i
    call put_text(out, text)
    do i = 1, 4
      call put_text(out, ' ')
      call put_hexadecimal(out, ishft(number, 8 - 8*i), 2)
    end do
    call end_line(out)
  end subroutine with_bytes

  subroutine with_real_register(out, start, first, behind, number)         ! first: the byte that has the register at bit 3
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: start, behind
    integer, intent(in) :: first
    integer(int64), intent(in) :: number
    call put_text(out, start)
    call put_text(out, ' ')
    call put_hexadecimal(out, int(first, int64), 2)
    call with_bytes(out, behind, number)
  end subroutine with_real_register

  subroutine load_registers(out)                     ! of C, from the frame
    type(buffer), intent(inout) :: out
    integer :: i
    if (runs_on_arm64) then
      do i = 1, reals
        call arm64_access(out, .true., .true., i - 1, real_area + 8*(i - 1))
        if (has_upper(i)) call with_number(out, 'load64 t0 t7', upper_area() + 8*(i - 1))
        if (has_upper(i)) call upper_to_register(out, i - 1)
      end do
      do i = 1, integers
        call arm64_access(out, .true., .false., i - 1, integer_area + 8*(i - 1))
      end do
      if (has_address_for_result) call arm64_access(out, .true., .false., 8, integer_area + 64)
      return
    end if
    do i = 1, reals
      call with_real_register(out, 'f2 41 0f 10', 135 + 8*(i - 1), '', real_area + 8*(i - 1))          ! movsd xmm, [t7 + n]
      if (has_upper(i)) call with_real_register(out, '41 0f 16', 135 + 8*(i - 1), '', upper_area() + 8*(i - 1))          ! movhps
    end do
    if (integers > 0) call with_bytes(out, '49 8b bf', integer_area)       ! mov rdi, [t7 + n]
    if (integers > 1) call with_bytes(out, '49 8b b7', integer_area + 8)   ! rsi
    if (integers > 2) call with_bytes(out, '49 8b 97', integer_area + 16)  ! rdx
    if (integers > 3) call with_bytes(out, '49 8b 8f', integer_area + 24)  ! rcx
    if (integers > 4) call with_bytes(out, '4d 8b 87', integer_area + 32)  ! r8
    if (integers > 5) call with_bytes(out, '4d 8b 8f', integer_area + 40)  ! r9
  end subroutine load_registers

  subroutine store_registers(out)
    type(buffer), intent(inout) :: out
    integer :: i
    if (runs_on_arm64) then
      do i = 0, 7
        call arm64_access(out, .false., .true., i, real_area + 8*i)
        if (has_upper(i + 1)) call upper_from_register(out, i)
        if (has_upper(i + 1)) call with_number(out, 'store64 t0 t7', upper_area() + 8*i)
      end do
      do i = 0, 8
        call arm64_access(out, .false., .false., i, integer_area + 8*i)
      end do
      return
    end if
    call with_bytes(out, '49 89 bf', integer_area)
    call with_bytes(out, '49 89 b7', integer_area + 8)
    call with_bytes(out, '49 89 97', integer_area + 16)
    call with_bytes(out, '49 89 8f', integer_area + 24)
    call with_bytes(out, '4d 89 87', integer_area + 32)
    call with_bytes(out, '4d 89 8f', integer_area + 40)
    do i = 1, 8
      call with_real_register(out, 'f2 41 0f 11', 135 + 8*(i - 1), '', real_area + 8*(i - 1))
      if (has_upper(i)) call with_real_register(out, '41 0f 17', 135 + 8*(i - 1), '', upper_area() + 8*(i - 1))
    end do
  end subroutine store_registers

  subroutine upper_to_register(out, r)               ! fmov v.d[1], t0
    type(buffer), intent(inout) :: out
    integer, intent(in) :: r
    call put_hexadecimal(out, 96_int64 + r, 2)
    call line(out, ' 02 af 9e')
  end subroutine upper_to_register

  subroutine upper_from_register(out, r)             ! fmov t0, v.d[1]
    type(buffer), intent(inout) :: out
    integer, intent(in) :: r
    call put_hexadecimal(out, 19_int64 + 32*r, 2)
    call line(out, ' 00 ae 9e')
  end subroutine upper_from_register

  function real_register(i) result(r)                ! of part i, from 0
    integer, intent(in) :: i
    integer :: r, k
    r = -1
    do k = 1, i
      if (part_class(k) == c_real) r = r + 1
    end do
  end function real_register

  subroutine copy_bytes(out, to, place, from, first, bytes)      ! by t0
    type(buffer), intent(inout) :: out
    character(len=2), intent(in) :: to, from
    integer(int64), intent(in) :: place, first, bytes
    integer(int64) :: done, step
    done = 0
    do while (done < bytes)
      step = 1
      if (bytes - done >= 4) step = 4
      if (bytes - done >= 8) step = 8
      if (step == 8) call put_text(out, 'load64 t0 ')
      if (step == 4) call put_text(out, 'load32 t0 ')
      if (step == 1) call put_text(out, 'load8 t0 ')
      call with_number(out, from, first + done)
      if (step == 8) call put_text(out, 'store64 t0 ')
      if (step == 4) call put_text(out, 'store32 t0 ')
      if (step == 1) call put_text(out, 'store8 t0 ')
      call with_number(out, to, place + done)
      done = done + step
    end do
  end subroutine copy_bytes

  subroutine write_name(out, start, name, behind)
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: start, behind
    integer, intent(in) :: name
    call put_text(out, start)
    call put_name(out, spelling, name)
    call put_text(out, behind)
    call end_line(out)
  end subroutine write_name

  subroutine take_extra(bytes)
    integer(int64), intent(in) :: bytes
    extra = extra - bytes
  end subroutine take_extra

  ! ------ Bridges: from ffc to C

  subroutine align_stacked()                         ! word_bytes: of the argument that comes there
    if (is_packed) stacked = word_bytes*((stacked + word_bytes - 1)/word_bytes)
  end subroutine align_stacked

  subroutine add_stacked()
    if (is_packed) stacked = stacked + word_bytes
    if (.not. is_packed) stacked = stacked + 8
  end subroutine add_stacked

  subroutine place_on_stack(type, place)             ! of a value that has no registers. find_parts knows it
    integer, intent(in) :: type
    integer(int64), intent(out) :: place
    if (is_long(type) .or. is_wide(type)) stacked = 16*((stacked + 15)/16)
    if (runs_on_arm64) then                          ! no later argument gets the registers that were too few
      if (part_class(1) == c_real) reals = 8
      if (part_class(1) == c_integer) integers = integer_registers
    end if
    word_bytes = part_bytes
    call align_stacked()
    place = stacked
    stacked = stacked + bytes_of(type)
    if (is_packed .and. part_bytes < 8) stacked = 4*((stacked + 3)/4)
    if (.not. is_packed .or. part_bytes == 8) stacked = 8*((stacked + 7)/8)
    word_bytes = 8
  end subroutine place_on_stack

  subroutine give_word(out, class)                   ! t0 is the next argument
    type(buffer), intent(inout) :: out
    integer, intent(in) :: class
    if (class == c_integer .and. integers < integer_registers) then
      call with_number(out, 'store64 t0 t7', integer_area + 8*integers)
      integers = integers + 1
    else if (class == c_real .and. reals < 8) then
      call with_number(out, 'store64 t0 t7', real_area + 8*reals)
      reals = reals + 1
    else if (class == c_upper) then
      call with_number(out, 'store64 t0 t7', upper_area() + 8*(reals - 1))
      has_upper(reals) = .true.
    else
      call align_stacked()
      call with_number(out, 'store64 t0 t5', stacked)                    ! the next one replaces the bytes that are too many
      call add_stacked()
    end if
    word_bytes = 8
  end subroutine give_word

  subroutine give_value(out, type)                   ! t1 is its address
    type(buffer), intent(inout) :: out
    integer, intent(in) :: type
    integer(int64) :: bytes, place
    integer :: i, class
    call find_parts(type)
    bytes = bytes_of(type)
    if (runs_on_arm64 .and. parts == 0) then         ! C gets the address of a copy
      call take_extra(8*((bytes + 7)/8))
      call copy_bytes(out, 't7', extra, 't1', 0_int64, bytes)
      call frame_address(out, extra)
      call give_word(out, c_integer)
    else if (fits()) then
      call take_extra(8*((bytes + 7)/8))
      if (.not. runs_on_arm64 .and. bytes <= 8) call take_extra(8_int64)
      call copy_bytes(out, 't7', extra, 't1', 0_int64, bytes)
      do i = 1, parts
        class = part_class(i)
        if (part_bytes == 8) call with_number(out, 'load64 t0 t7', extra + 8*(i - 1))
        if (part_bytes == 4) call with_number(out, 'load32 t0 t7', extra + 4*(i - 1))
        call give_word(out, class)
      end do
    else
      call place_on_stack(type, place)
      call copy_bytes(out, 't5', place, 't1', 0_int64, bytes)
    end if
  end subroutine give_value

  subroutine give_closure(out)                       ! t0 is its address
    type(buffer), intent(inout) :: out
    call line(out, 'push t0')
    call line(out, 'call c_address')
    call line(out, 'drop 8')
    call give_word(out, c_integer)
  end subroutine give_closure

  function is_text_with_box(d) result(answer)        ! character(*) of a procedure with bind(c)
    integer, intent(in) :: d
    logical :: answer
    answer = .false.
    if (passing_of(d, .false.) /= f_text .or. symbol(d)%is_value) return
    answer = types(symbol(d)%type)%length <= 0
  end function is_text_with_box

  subroutine give_text_box(out, place, kind)         ! t0: address of the text, place: its length. A missing one stays missing
    type(buffer), intent(inout) :: out
    integer(int64), intent(in) :: place
    integer, intent(in) :: kind
    call take_extra(24_int64)
    jumps = jumps + 1
    call jump_if_missing(out)
    call with_number(out, 'store64 t0 t7', extra)
    call with_number(out, 'load32 t0 t7', place)
    if (kind == 4 .and. .not. runs_on_arm64) call line(out, '49 c1 e0 02')                 ! shl t0, 2
    if (kind == 4 .and. runs_on_arm64) call line(out, '73 f6 7e d3')
    call with_number(out, 'store64 t0 t7', extra + 8)
    call with_number(out, 'set t0', 1_int64)         ! version 1 and rank 0, attribute 2 and type
    call with_number(out, 'store32 t0 t7', extra + 16)
    call with_number(out, 'set t0', 512 + ishft(int(5 + 256*kind, int64), 16))
    call with_number(out, 'store32 t0 t7', extra + 20)
    call frame_address(out, extra)
    call end_of_jump(out)
  end subroutine give_text_box

  subroutine jump_if_missing(out)
    type(buffer), intent(inout) :: out
    call put_text(out, 'jump_is t0 0 c_missing_')
    call put_decimal(out, int(jumps, int64))
    call end_line(out)
  end subroutine jump_if_missing

  subroutine end_of_jump(out)
    type(buffer), intent(inout) :: out
    call put_text(out, ':c_missing_')
    call put_decimal(out, int(jumps, int64))
    call end_line(out)
  end subroutine end_of_jump

  subroutine give_argument(out, d, is_c, place)      ! place: of the parameter
    type(buffer), intent(inout) :: out
    integer, intent(in) :: d
    logical, intent(in) :: is_c
    integer(int64), intent(inout) :: place
    integer :: form
    form = passing_of(d, .false.)
    if (form == f_none) return
    if (form == f_text .or. form == f_raw_text) place = place + 8
    call with_number(out, 'load64 t0 t7', place)
    place = place + 8
    if (is_c .and. is_text_with_box(d)) then
      call give_text_box(out, place - 16, types(symbol(d)%type)%kind)
      call give_word(out, c_integer)
    else if (form == f_closure) then
      call give_closure(out)
    else if (form == f_value) then
      word_bytes = type_bytes(ir_type(symbol(d)%type))
      call give_word(out, value_class(symbol(d)%type))
    else if (symbol(d)%is_value) then
      call line(out, 'copy t1 t0')
      if (types(symbol(d)%type)%base == b_character) then
        call line(out, 'load8 t0 t1 0')
        word_bytes = 1
        call give_word(out, c_integer)
      else
        call give_value(out, symbol(d)%type)
      end if
    else
      if (form == f_box .and. types(symbol(d)%type)%base == b_any .and. symbol(d)%rank == 0) then
        jumps = jumps + 1
        call jump_if_missing(out)
        call line(out, 'load64 t0 t0 0')
        call end_of_jump(out)
      end if
      call give_word(out, c_integer)
    end if
  end subroutine give_argument

  subroutine load_length(out, place)                 ! of a text. The address is behind it, and an absent one has the length 0
    type(buffer), intent(inout) :: out
    integer(int64), intent(in) :: place
    call with_number(out, 'load64 t0 t7', place + 8)
    jumps = jumps + 1
    call jump_if_missing(out)
    call with_number(out, 'load32 t0 t7', place)
    call end_of_jump(out)
  end subroutine load_length

  subroutine give_length(out, d, place)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: d
    integer(int64), intent(inout) :: place
    integer :: form
    form = passing_of(d, .false.)
    if (form == f_none) return
    if (form == f_text .or. form == f_raw_text) then
      call load_length(out, place)
      call give_word(out, c_integer)
      place = place + 8
    end if
    place = place + 8
  end subroutine give_length

  ! A procedure of C may get a text in one call and a number in another, as those of MPI do. Each kind of call needs its own bridge.
  ! name: of the bridge for the shape that was noted last. s: the procedure
  subroutine name_shape(s, name)
    integer, intent(in) :: s
    integer, intent(out) :: name
    integer :: i, place, e
    place = int(symbol(s)%place)
    name = place
    e = find_in(global_scope, symbol(s)%name)
    if (e > 0) then
      if (symbol(entry(e)%symbol)%arguments >= 0) then               ! the program has the procedure
        call forget_last_shape()
        return
      end if
    end if
    do i = 1, shapes - 1
      if (shape_of(i) /= place) then
        if (shape_procedure(i) == 0) cycle
        if (int(symbol(shape_procedure(i))%place) /= place) cycle
      end if
      name = shape_of(i)
      if (is_same_shape(shape_first(i), shape_first(shapes))) then
        call forget_last_shape()
        return
      end if
      name = 0
    end do
    if (name > 0) return                             ! the first call
    call name_of_text('.shape.', symbol(s)%name, shapes, name)
    shape_of(shapes) = name
    shape_procedure(shapes) = s
  end subroutine name_shape

  subroutine forget_last_shape()
    shape_text%length = shape_first(shapes) - 1
    shapes = shapes - 1
  end subroutine forget_last_shape

  function is_same_shape(first, second) result(answer)
    integer, intent(in) :: first, second
    logical :: answer
    integer :: i
    i = 0
    do while (shape_text%c(first + i) == shape_text%c(second + i))
      answer = shape_text%c(first + i) == ' '
      if (answer) return
      i = i + 1
    end do
    answer = .false.
  end function is_same_shape

  function find_shape(name) result(first)            ! 0: none
    integer, intent(in) :: name
    integer :: first, i
    first = 0
    do i = shapes, 1, -1
      if (shape_of(i) == name) first = shape_first(i)
    end do
  end function find_shape

  subroutine give_shape(out, first, place, behind)           ! arguments of which only the kind is known, then the lengths
    type(buffer), intent(inout) :: out
    integer, intent(in) :: first
    integer(int64), intent(in) :: place
    integer(int64), intent(out) :: behind
    integer(int64) :: at
    integer :: i, type
    at = place
    behind = place
    if (first == 0) then                             ! it is only an argument itself: six addresses will do
      do i = 1, 6
        call with_number(out, 'load64 t0 t7', at)
        call give_word(out, c_integer)
        at = at + 8
      end do
      return
    end if
    i = first
    do while (shape_text%c(i) /= ' ')
      if (shape_text%c(i) == 't') at = at + 8
      call with_number(out, 'load64 t0 t7', at)
      if (shape_text%c(i) == 'p') then
        call give_closure(out)
      else if (shape_text%c(i) == 'v') then
        call find_shape_type(i, type)
        word_bytes = type_bytes(type)
        if (type == t_f32 .or. type == t_f64) call give_word(out, c_real)
        if (type /= t_f32 .and. type /= t_f64) call give_word(out, c_integer)
      else if (shape_text%c(i) == 'c' .or. shape_text%c(i) == 'z') then              ! the address of a complex value
        call line(out, 'load64 t0 t0 0')
        call give_word(out, c_real)
        if (shape_text%c(i) == 'z') then
          call with_number(out, 'load64 t0 t7', at)
          call line(out, 'load64 t0 t0 8')
          call give_word(out, c_real)
        end if
      else
        call give_word(out, c_integer)
      end if
      at = at + 8
      i = i + 1
    end do
    behind = at
    at = place
    i = first
    do while (shape_text%c(i) /= ' ')
      if (shape_text%c(i) == 't') then
        call load_length(out, at)
        call give_word(out, c_integer)
        at = at + 8
      else if (shape_text%c(i) == 'v') then
        call find_shape_type(i, type)
      end if
      at = at + 8
      i = i + 1
    end do
  end subroutine give_shape

  subroutine find_shape_type(i, type)                ! i: at the letter v, then at the last digit behind it
    integer, intent(inout) :: i
    integer, intent(out) :: type
    type = 0
    do
      if (ichar(shape_text%c(i + 1)) < 48 .or. ichar(shape_text%c(i + 1)) > 57) exit
      i = i + 1
      type = 10*type + ichar(shape_text%c(i)) - 48
    end do
  end subroutine find_shape_type

  subroutine give_arguments(out, p, name, is_c, place)           ! place: behind them
    type(buffer), intent(inout) :: out
    integer, intent(in) :: p, name
    logical, intent(in) :: is_c
    integer(int64), intent(out) :: place
    integer(int64) :: first
    integer :: e, i, shape
    integers = 0
    reals = 0
    stacked = 0
    extra = upper_area()
    do i = 1, 8
      has_upper(i) = .false.
    end do
    has_address_for_result = .false.
    first = 16
    if (p > 0) then
      if (result_form(p) > f_value) then
        first = 24
        parts = 1
        if (.not. is_letter_result(p)) call find_parts(symbol(p)%type)
        if (parts == 0 .and. .not. is_c_long(p)) then
          call line(out, 'load64 t0 t7 10')
          has_address_for_result = runs_on_arm64
          if (runs_on_arm64) call with_number(out, 'store64 t0 t7', integer_area + 64)
          if (.not. runs_on_arm64) call give_word(out, c_integer)
        end if
      end if
    end if
    place = first
    if (p == 0) then
      call give_shape(out, 0, first, place)
    else if (symbol(p)%arguments < 0) then
      shape = find_shape(name)
      if (shape == 0) shape = find_shape(-p)         ! an argument itself
      call give_shape(out, shape, first, place)
    else if (symbol(p)%arguments > 0) then
      e = scope(symbol(p)%inner)%first
      do i = 1, symbol(p)%arguments
        call give_argument(out, entry(e)%symbol, is_c, place)
        e = entry(e)%next
      end do
      if (.not. is_c) then
        first = 16
        if (result_form(p) > f_value) first = 24
        e = scope(symbol(p)%inner)%first
        do i = 1, symbol(p)%arguments
          call give_length(out, entry(e)%symbol, first)
          e = entry(e)%next
        end do
      end if
    end if
  end subroutine give_arguments

  subroutine write_bridge(out, interface_number, name, is_pointer)          ! is_pointer: the address is the last parameter
    type(buffer), intent(inout) :: out
    integer, intent(in) :: interface_number, name    ! as in note_pointer
    logical, intent(in) :: is_pointer
    integer :: p, start
    integer(int64) :: place, kept
    logical :: is_c
    p = abs(interface_number)
    is_c = .true.
    if (p > 0) then
      is_c = c_name(p) /= 0
      if (makes_objects .and. is_pointer .and. .not. has_plain_arguments(p)) then
        call begin_label(out, name)                  ! C cannot give such a procedure
        if (.not. runs_on_arm64) call line(out, '0f 0b')                 ! ud2
        if (runs_on_arm64) call line(out, '00 00 20 d4')                 ! brk 0
        return
      end if
      if (makes_objects .and. .not. is_pointer) then
        call write_direct_jump(out, p, name)
        if (.not. has_plain_arguments(p)) return     ! C cannot have it
      else if (.not. has_plain_arguments(p)) then    ! the linker shows this name, if the procedure is needed
        call write_name(out, ':', name, '')
        call line(out, 'ff 15')
        call write_name(out, ':', name, '.place')
        call line(out, '00 00 00 00')
        call write_import(name)
        call write_row_name(symbol(p)%name, '_ with descriptors')
        return
      end if
    end if
    if (is_pointer .or. .not. makes_objects) call begin_label(out, name)
    call line(out, 'push t7')
    call line(out, 'stack_to t7')
    start = out%length                               ! the first time only counts
    call give_arguments(out, p, name, is_c, place)
    out%length = start
    call with_number(out, 'reserve', 8*((stacked + 7)/8) + 16 - extra)
    if (.not. runs_on_arm64) call line(out, '48 83 e4 f0')               ! and rsp, -16
    if (runs_on_arm64) call line(out, '9c ef 7c 92')
    kept = extra - 8                                 ! nothing stands there
    call with_number(out, 'store64 t5 t7', kept)
    call line(out, 'stack_to t5')
    call give_arguments(out, p, name, is_c, place)
    if (is_pointer) call with_number(out, 'load64 t3 t7', place)
    call load_registers(out)
    if (runs_on_arm64) then
      call before_c(out)
      if (is_pointer) call line(out, 'c0 02 3f d6')  ! blr t3
      if (.not. is_pointer) call write_c_name(out, 'call_c "', p)
      call behind_c(out)
      if (p > 0) call take_result(out, p)
      call with_number(out, 'load64 t5 t7', kept)
      call line(out, 'stack_from t7')
      call line(out, 'pop t7')
      call line(out, 'return')
      if (is_pointer) return
      call write_name(out, ':', name, '.place')      ! for c_address
      call write_c_name(out, 'address_c t0 "', p)
      call line(out, 'return')
      return
    end if
    call line(out, 'b8 08 00 00 00')                 ! mov eax, 8: real registers for a function with any number of arguments
    if (is_pointer) then
      call line(out, 'call_address t3')
    else
      call line(out, 'ff 15')                        ! call [rip + n]
      call write_name(out, ':', name, '.place')
      call line(out, '00 00 00 00')
      call write_import(name)
      if (c_name(p) /= 0) call write_row_name(c_name(p), '')
      if (c_name(p) == 0) call write_row_name(symbol(p)%name, '_')
    end if
    if (p > 0) call take_result(out, p)
    call with_number(out, 'load64 t5 t7', kept)
    call line(out, 'stack_from t7')
    call line(out, 'pop t7')
    call line(out, 'return')
  end subroutine write_bridge

  subroutine write_c_name(out, start, p)
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: start
    integer, intent(in) :: p
    call put_text(out, start)
    if (c_name(p) /= 0) call put_name(out, spelling, c_name(p))
    if (c_name(p) == 0) call put_name(out, spelling, symbol(p)%name)
    if (c_name(p) == 0) call put_text(out, '_')
    call line(out, '"')
  end subroutine write_c_name

  subroutine begin_label(out, name)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: name
    if (makes_objects) call write_name(out, '.procedure ', name, '')
    if (.not. makes_objects) call write_name(out, ':', name, '')
  end subroutine begin_label

  ! If another object file of ffc has the procedure with these arguments, it is called as within a program. Its name for the linker
  ! tells how it gets them, so others are called as procedures of C
  subroutine write_direct_jump(out, p, name)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: p, name
    logical :: is_plain
    integer :: shape
    is_plain = has_plain_arguments(p)
    call begin_label(out, name)
    if (runs_on_arm64) then
      shape = 1
      if (symbol(p)%arguments < 0) shape = find_shape(name)
      if (is_plain) call put_text(out, 'address_if t0 ')
      if (.not. is_plain) call put_text(out, 'address_c t0 ')
      call write_direct_name(out, p, name, shape > 0)
      call end_line(out)
      if (is_plain) call line(out, '53 00 00 b4')    ! cbz t0, behind the jump
      call line(out, 'jump_address t0')
      return
    end if
    call line(out, '4c 8b 05')                       ! mov t0, [rip + n]
    call write_name(out, ':', name, '.direct')
    call line(out, '00 00 00 00')
    if (is_plain) call line(out, '4d 85 c0 74 03')   ! test t0, t0. je behind the jump
    call line(out, 'jump_address t0')
    if (is_plain) call write_name(rows, '05 >', name, '.direct')
    if (.not. is_plain) call write_name(rows, '01 >', name, '.direct')
    shape = 1                                        ! an argument itself, of which nothing is known
    if (symbol(p)%arguments < 0) shape = find_shape(name)
    call write_direct_name(rows, p, name, shape > 0)
    call line(rows, ' 00')
  end subroutine write_direct_jump

  subroutine write_direct_name(out, s, name, has_shape)        ! name_.ffc.n.ap: no result, gets an address and a procedure
    type(buffer), intent(inout) :: out
    integer, intent(in) :: s, name
    logical, intent(in) :: has_shape
    integer :: e, d, i, shape, form
    call put_byte_to(out, 34)
    if (c_name(s) /= 0) call put_name(out, spelling, c_name(s))
    if (c_name(s) == 0) call put_name(out, spelling, symbol(s)%name)
    if (c_name(s) == 0) call put_text(out, '_')
    call put_text(out, '.ffc')
    if (.not. has_shape) then
      call put_byte_to(out, 34)
      return
    end if
    call put_text(out, '.')
    call put_form(out, result_form(s), symbol(s)%type)
    call put_text(out, '.')
    if (symbol(s)%arguments < 0) then
      shape = find_shape(name)
      if (shape > 0) then
        do while (shape_text%c(shape) /= ' ')
          call put_byte_to(out, ichar(shape_text%c(shape)))
          shape = shape + 1
        end do
      end if
    else if (symbol(s)%arguments > 0) then
      e = scope(symbol(s)%inner)%first
      do i = 1, symbol(s)%arguments
        d = entry(e)%symbol
        form = passing_of(d, .false.)
        if (symbol(d)%is_star) form = f_address      ! callers pass a value without a meaning
        if (form /= f_none) call put_form(out, form, symbol(d)%type)
        e = entry(e)%next
      end do
    end if
    call put_byte_to(out, 34)
  end subroutine write_direct_name

  subroutine put_form(out, form, type)               ! the letters are those of the shapes
    type(buffer), intent(inout) :: out
    integer, intent(in) :: form, type
    select case (form)
    case (f_none)
      call put_text(out, 'n')
    case (f_value)
      call put_text(out, 'v')
      call put_decimal(out, int(ir_type(type), int64))
    case (f_text, f_raw_text)
      call put_text(out, 't')
    case (f_box)
      call put_text(out, 'b')
    case (f_closure)
      call put_text(out, 'p')
    case default
      call put_text(out, 'a')
    end select
  end subroutine put_form

  subroutine write_import(name)                      ! a library may not have what only procedures for C need, perhaps nobody calls them
    integer, intent(in) :: name
    if (makes_objects .or. has_all_functions) then
      call write_name(rows, '01 >', name, '.place')
      return
    end if
    if (is_needed_by_start(name)) call write_name(rows, '01 >', name, '.place')
    if (.not. is_needed_by_start(name)) call write_name(rows, '05 >', name, '.place')
  end subroutine write_import

  subroutine take_result(out, p)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: p
    integer :: form, i, first
    form = result_form(p)
    if (form == f_none) return
    if (is_letter_result(p)) then                    ! the letter stands in the box itself, in the place of the version
      call line(out, 'load64 t1 t7 10')
      if (.not. runs_on_arm64) call line(out, '41 88 41 10')             ! mov [t1 + 16], al
      if (runs_on_arm64) call line(out, '80 42 00 39')
      call line(out, 'set t0 0')
      call line(out, 'store32 t0 t1 14')
      call line(out, 'set t0 1')
      call line(out, 'store64 t0 t1 8')
      call line(out, 'copy t0 t1')
      call line(out, 'add_number t0 10')
      call line(out, 'store64 t0 t1 0')
      return
    end if
    if (form == f_value) then
      if (value_class(symbol(p)%type) == c_real) then
        if (.not. runs_on_arm64) call line(out, '66 49 0f 7e c0')        ! movq r8, xmm0
        if (runs_on_arm64) call line(out, '13 00 66 9e')
        return
      end if
      if (runs_on_arm64) then
        call extend_from_c(out, type_bytes(ir_type(symbol(p)%type)), .true.)
        return
      end if
      select case (type_bytes(ir_type(symbol(p)%type)))
      case (1)
        call line(out, '4c 0f be c0')                ! movsx r8, al
      case (2)
        call line(out, '4c 0f bf c0')
      case (4)
        call line(out, '4c 63 c0')
      case default
        call line(out, '49 89 c0')
      end select
      return
    end if
    if (is_c_long(p)) then
      call line(out, 'load64 t1 t7 10')
      call line(out, '41 db 39')                     ! fstp tbyte [t1]
      if (types(symbol(p)%type)%base == b_complex) call line(out, '41 db 79 10')                 ! [t1 + 16]
      return
    end if
    call find_parts(symbol(p)%type)
    if (parts == 0) return
    if (runs_on_arm64) then
      do i = 1, parts
        if (part_class(i) == c_upper) then
          call upper_from_register(out, real_register(i))
          call with_number(out, 'store64 t0 t7', result_area + 8*(i - 1))
        else if (part_class(i) == c_real) then
          call arm64_access(out, .false., .true., real_register(i), result_area + 8*(i - 1))
        else
          call arm64_access(out, .false., .false., i - 1, result_area + 8*(i - 1))
        end if
      end do
      call line(out, 'load64 t1 t7 10')
      do i = 1, parts
        if (part_bytes == 8) call copy_bytes(out, 't1', 8_int64*(i - 1), 't7', result_area + 8*(i - 1), &
                                             min(8_int64, bytes_of(symbol(p)%type) - 8*(i - 1)))
        if (part_bytes == 4) call copy_bytes(out, 't1', 4_int64*(i - 1), 't7', result_area + 8*(i - 1), 4_int64)
      end do
      return
    end if
    first = 0                                        ! results of this class before the present one
    do i = 1, parts
      if (i == 2 .and. part_class(1) == part_class(2)) first = 1
      if (part_class(i) == c_real) call with_real_register(out, 'f2 41 0f 11', 135 + 8*first, '', result_area + 8*(i - 1))
      if (part_class(i) == c_upper) call with_real_register(out, '41 0f 17', 135, '', result_area + 8*(i - 1))      ! movhps
      if (part_class(i) == c_integer .and. first == 0) call with_bytes(out, '49 89 87', result_area + 8*(i - 1))       ! rax
      if (part_class(i) == c_integer .and. first == 1) call with_bytes(out, '49 89 97', result_area + 8*(i - 1))       ! rdx
    end do
    call line(out, 'load64 t1 t7 10')
    call copy_bytes(out, 't1', 0_int64, 't7', result_area, bytes_of(symbol(p)%type))
  end subroutine take_result

  ! ------ Twins: from C to ffc. The parameters of ffc are first collected in the frame

  subroutine get_word(out, class)                    ! the next argument to t0
    type(buffer), intent(inout) :: out
    integer, intent(in) :: class
    if (class == c_integer .and. integers < integer_registers) then
      call with_number(out, 'load64 t0 t7', integer_area + 8*integers)
      integers = integers + 1
    else if (class == c_real .and. reals < 8) then
      call with_number(out, 'load64 t0 t7', real_area + 8*reals)
      reals = reals + 1
    else if (class == c_upper) then
      call with_number(out, 'load64 t0 t7', upper_area() + 8*(reals - 1))
      has_upper(reals) = .true.
    else
      call align_stacked()
      call with_number(out, 'load64 t0 t7', first_on_stack + stacked)
      call add_stacked()
    end if
    word_bytes = 8
  end subroutine get_word

  subroutine put_parameter(out, place)               ! t0
    type(buffer), intent(inout) :: out
    integer(int64), intent(inout) :: place
    call with_number(out, 'store64 t0 t7', place)
    place = place + 8
  end subroutine put_parameter

  subroutine frame_address(out, place)               ! to t0
    type(buffer), intent(inout) :: out
    integer(int64), intent(in) :: place
    call line(out, 'copy t0 t7')
    call with_number(out, 'add_number t0', place)
  end subroutine frame_address

  subroutine get_value(out, type)                    ! its address to t0
    type(buffer), intent(inout) :: out
    integer, intent(in) :: type
    integer :: i, class
    integer(int64) :: place
    call find_parts(type)
    if (runs_on_arm64 .and. parts == 0) then         ! C gives the address
      call get_word(out, c_integer)
    else if (fits()) then
      call take_extra(16_int64)
      if (parts > 2) call take_extra(16_int64)
      do i = 1, parts
        class = part_class(i)
        call get_word(out, class)
        if (part_bytes == 8) call with_number(out, 'store64 t0 t7', extra + 8*(i - 1))
        if (part_bytes == 4) call with_number(out, 'store32 t0 t7', extra + 4*(i - 1))
      end do
      call frame_address(out, extra)
    else
      call place_on_stack(type, place)
      call frame_address(out, first_on_stack + place)
    end if
  end subroutine get_value

  subroutine get_text_box(out, kind, place)          ! two parameters: length and address
    type(buffer), intent(inout) :: out
    integer, intent(in) :: kind
    integer(int64), intent(inout) :: place
    call get_word(out, c_integer)
    call with_number(out, 'store64 t0 t7', place)
    call with_number(out, 'store64 t0 t7', place + 8)
    jumps = jumps + 1
    call jump_if_missing(out)
    call line(out, 'load64 t1 t0 0')
    call with_number(out, 'store64 t1 t7', place + 8)
    call line(out, 'load64 t1 t0 8')
    if (kind == 4 .and. .not. runs_on_arm64) call line(out, '49 c1 e9 02')                 ! shr t1, 2
    if (kind == 4 .and. runs_on_arm64) call line(out, '94 fe 42 d3')
    call with_number(out, 'store64 t1 t7', place)
    call end_of_jump(out)
    place = place + 16
  end subroutine get_text_box

  subroutine get_argument(out, d, is_c, place)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: d
    logical, intent(in) :: is_c
    integer(int64), intent(inout) :: place
    integer :: form, name, p, i
    integer(int64) :: length
    form = passing_of(d, .false.)
    if (form == f_none) return
    if (is_c .and. is_text_with_box(d)) then
      call get_text_box(out, types(symbol(d)%type)%kind, place)
      return
    end if
    if (form == f_text .or. form == f_raw_text) then ! the length of gfortran follows later
      length = types(symbol(d)%type)%length
      if (length <= 0) length = 1
      call with_number(out, 'set t0', length)
      call put_parameter(out, place)
    end if
    if (form == f_closure) then
      p = interface_of(d)
      if (p == d .and. symbol(d)%arguments < 0) p = 0
      if (p > 0) then
        if (.not. is_procedure_kind(p)) p = 0
      end if
      if (p == 0 .and. symbol(d)%arguments < 0) p = -d
      call note_pointer(p, name)
      do i = 1, bridges
        if (bridge_name(i) == name) is_bridge_needed(i) = .true.
      end do
      call take_extra(16_int64)
      call get_word(out, c_integer)
      call with_number(out, 'store64 t0 t7', extra + 8)
      call write_name(out, 'address t0 ', name, '')
      call with_number(out, 'store64 t0 t7', extra)
      call frame_address(out, extra)
    else if (form == f_value) then
      word_bytes = type_bytes(ir_type(symbol(d)%type))
      call get_word(out, value_class(symbol(d)%type))
      if (value_class(symbol(d)%type) == c_integer .and. runs_on_arm64) then
        call extend_from_c(out, int(bytes_of(symbol(d)%type)), .false.)
      else if (value_class(symbol(d)%type) == c_integer) then            ! C leaves anything in the other bits
        if (bytes_of(symbol(d)%type) == 1) call line(out, '4d 0f be c0')           ! movsx r8, r8b
        if (bytes_of(symbol(d)%type) == 2) call line(out, '4d 0f bf c0')           ! movsx r8, r8w
      end if
    else if (symbol(d)%is_value) then
      if (types(symbol(d)%type)%base == b_character) then
        call take_extra(16_int64)
        word_bytes = 1
        call get_word(out, c_integer)
        call with_number(out, 'store64 t0 t7', extra)
        call frame_address(out, extra)
      else
        call get_value(out, symbol(d)%type)
      end if
    else
      call get_word(out, c_integer)
      if (form == f_box .and. symbol(d)%rank == 0 .and. types(symbol(d)%type)%base == b_any) then
        call take_extra(int(box_bytes(0, .true.), int64))      ! type(*): the box of an unknown object
        jumps = jumps + 1
        call jump_if_missing(out)
        call with_number(out, 'store64 t0 t7', extra)
        call frame_address(out, extra)
        call end_of_jump(out)
      end if
    end if
    call put_parameter(out, place)
  end subroutine get_argument

  subroutine get_length(out, d, place)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: d
    integer(int64), intent(inout) :: place
    integer :: form
    form = passing_of(d, .false.)
    if (form == f_none) return
    if (form == f_text .or. form == f_raw_text) then
      call get_word(out, c_integer)
      call put_parameter(out, place)
    end if
    place = place + 8
  end subroutine get_length

  subroutine get_arguments(out, s, link, first, behind)          ! first: place of the parameters
    type(buffer), intent(inout) :: out
    integer, intent(in) :: s, link
    integer(int64), intent(in) :: first
    integer(int64), intent(out) :: behind
    integer(int64) :: place
    integer :: e, i
    logical :: is_c
    is_c = c_name(s) /= 0
    integers = 0
    reals = 0
    stacked = 0
    extra = result_area
    do i = 1, 8
      has_upper(i) = .false.
    end do
    behind = first
    if (is_letter_result(s)) then
      call take_extra(32_int64)                      ! a box, directly below the area for results
      call frame_address(out, extra)
      call put_parameter(out, behind)
    else if (is_c_long(s)) then
      call take_extra(32_int64)                      ! at the same place
      call frame_address(out, extra)
      call put_parameter(out, behind)
    else if (result_form(s) > f_value) then
      call find_parts(symbol(s)%type)
      if (parts == 0) then
        if (runs_on_arm64) call with_number(out, 'load64 t0 t7', integer_area + 64)
        if (.not. runs_on_arm64) call get_word(out, c_integer)
        call with_number(out, 'store64 t0 t7', result_area)
      else
        call frame_address(out, result_area)
      end if
      call put_parameter(out, behind)
    end if
    extra = upper_area()
    if (link > 0) call take_extra(16_int64)          ! link_area
    place = behind
    if (symbol(s)%arguments > 0) then
      e = scope(symbol(s)%inner)%first
      do i = 1, symbol(s)%arguments
        call get_argument(out, entry(e)%symbol, is_c, behind)
        e = entry(e)%next
      end do
      e = scope(symbol(s)%inner)%first
      if (.not. is_c) then
        do i = 1, symbol(s)%arguments
          call get_length(out, entry(e)%symbol, place)
          e = entry(e)%next
        end do
      end if
    end if
    if (link > 0) then
      if (makes_objects) then
        call with_number(out, 'load64 t0 t7', link_area)
      else
        call write_name(out, 'address t0 ', link, '')
        call line(out, 'add t0 t6')
        call line(out, 'load64 t0 t0 0')
      end if
      call put_parameter(out, behind)
    end if
  end subroutine get_arguments

  function is_c_long(s) result(answer)               ! the function s gives a long double or two
    integer, intent(in) :: s
    logical :: answer
    answer = .false.
    if (result_form(s) == f_address) answer = is_long_result(symbol(s)%type)
  end function is_c_long

  subroutine write_twin(out, s, name, link)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: s, name, link
    integer :: start, i, form
    integer(int64) :: behind, bytes, lowest
    link_area = upper_area() - 16
    call write_name(out, ':', name, '.twin')
    if (runs_on_arm64) then
      call open_for_c(out)
    else
      call line(out, 'push t4')
      call line(out, 'push t5')
      call line(out, 'push t6')
      call line(out, 'push t7')
      call line(out, 'stack_to t7')
    end if
    start = out%length
    call get_arguments(out, s, link, 0_int64, behind)
    out%length = start
    bytes = behind                                   ! of the parameters
    lowest = extra - bytes
    call with_number(out, 'reserve', -lowest)
    if (link > 0 .and. makes_objects) then           ! the stub of this activation has it in r10 or x9
      if (runs_on_arm64) then
        call line(out, '50 63 04 d1 09 02 00 f9')    ! sub x16, x26, 280. str x9, [x16]
      else
        call with_number(out, 'store64 t2 t7', link_area)
      end if
    end if
    call store_registers(out)
    if (makes_objects) then                          ! the data stand where they are
      call line(out, 'set t6 0')
    else
      call line(out, '4c 8b 35')                     ! mov t6, [rip + n]
      call write_name(out, ':', name, '.data')
      call line(out, '00 00 00 00')
      call write_name(rows, '02 >', name, '.data')
      call line(rows, '00')
    end if
    call get_arguments(out, s, link, lowest, behind)
    do i = int(bytes/8), 1, -1
      call with_number(out, 'load64 t0 t7', lowest + 8*(i - 1))
      call line(out, 'push t0')
    end do
    call write_name(out, 'call ', name, '')
    form = result_form(s)
    if (is_letter_result(s)) then
      call with_number(out, 'load64 t0 t7', result_area - 32)
      if (.not. runs_on_arm64) call line(out, '41 0f b6 00')             ! movzx eax, byte [t0]
      if (runs_on_arm64) call line(out, '60 02 40 39')
    else if (is_c_long(s)) then
      if (types(symbol(s)%type)%base == b_complex) call with_bytes(out, '41 db af', result_area - 16)
      call with_bytes(out, '41 db af', result_area - 32)                                       ! fld tbyte [t7 + n]
    else if (form == f_value .and. runs_on_arm64) then
      call line(out, 'e0 03 13 aa')                  ! mov x0, t0
      if (value_class(symbol(s)%type) == c_real) call line(out, '60 02 67 9e')                 ! fmov d0, t0
    else if (form == f_value) then
      call line(out, '4c 89 c0')                     ! mov rax, r8
      if (value_class(symbol(s)%type) == c_real) call line(out, '66 49 0f 6e c0')              ! movq xmm0, r8
    else if (form > f_value) then
      call give_result(out, symbol(s)%type)
    end if
    if (runs_on_arm64) then
      call close_for_c(out)
      return
    end if
    call line(out, 'stack_from t7')
    call line(out, 'pop t7')
    call line(out, 'pop t6')
    call line(out, 'pop t5')
    call line(out, 'pop t4')
    call line(out, 'return')
  end subroutine write_twin

  subroutine with_real_bits(out, r)                  ! fmov d, t0
    type(buffer), intent(inout) :: out
    integer, intent(in) :: r
    call put_hexadecimal(out, 96_int64 + r, 2)
    call line(out, ' 02 67 9e')
  end subroutine with_real_bits

  subroutine give_result(out, type)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: type
    integer :: i, first
    call find_parts(type)
    if (runs_on_arm64) then
      do i = 1, parts
        if (part_bytes == 4) call with_number(out, 'load32 t0 t7', result_area + 4*(i - 1))
        if (part_bytes == 4) call with_real_bits(out, i - 1)
        if (part_class(i) == c_upper) then
          call with_number(out, 'load64 t0 t7', result_area + 8*(i - 1))
          call upper_to_register(out, real_register(i))
        else if (part_bytes == 8 .and. part_class(i) == c_real) then
          call arm64_access(out, .true., .true., real_register(i), result_area + 8*(i - 1))
        else if (part_bytes == 8) then
          call arm64_access(out, .true., .false., i - 1, result_area + 8*(i - 1))
        end if
      end do
      return
    end if
    if (parts == 0) call with_bytes(out, '49 8b 87', result_area)          ! mov rax, [t7 + n]: the address that C gave
    first = 0
    do i = 1, parts
      if (i == 2 .and. part_class(1) == part_class(2)) first = 1
      if (part_class(i) == c_real) call with_real_register(out, 'f2 41 0f 10', 135 + 8*first, '', result_area + 8*(i - 1))
      if (part_class(i) == c_upper) call with_real_register(out, '41 0f 16', 135, '', result_area + 8*(i - 1))
      if (part_class(i) == c_integer .and. first == 0) call with_bytes(out, '49 8b 87', result_area + 8*(i - 1))
      if (part_class(i) == c_integer .and. first == 1) call with_bytes(out, '49 8b 97', result_area + 8*(i - 1))
    end do
  end subroutine give_result

  ! ------ All of them, and the tables

  ! Names for the object file: 1 and the place of a call of a function from elsewhere, 2 and the place of a use of the word that keeps t6,
  ! 3 and a procedure for others, 10 and the place of a use of the memory for data. Behind the distance to the place stands the name with a byte 0. A byte 0 ends the table
  subroutine write_all_calls(out)
    type(buffer), intent(inout) :: out
    integer :: i, k
    call write_wide_functions(out)
    do i = 1, calls
      k = int(symbol(outside(i))%place)
      if (.not. is_inside(i) .and. is_reachable(k)) call write_bridge(out, outside(i), k, .false.)
    end do
    do i = 1, shapes
      if (shape_procedure(i) == 0) cycle
      if (is_reachable(shape_of(i))) call write_bridge(out, shape_procedure(i), shape_of(i), .false.)
    end do
    do i = 1, twins
      if (is_reachable(twin_name(i))) call write_twin(out, twin_of(i), twin_name(i), twin_link(i))
    end do
    do i = 1, bridges
      k = bridge_name(i)
      if (is_bridge_needed(i) .or. is_reachable(k)) call write_bridge(out, bridge_of(i), k, .true.)
    end do
  end subroutine write_all_calls

  subroutine write_object_calls(out, start, first_values)        ! names of the main program and of the procedure for first values
    type(buffer), intent(inout) :: out
    integer, intent(in) :: start, first_values       ! 0: there is none
    integer :: i, s
    call write_commons(constants, out, rows)
    call write_all_calls(out)
    if (first_values > 0) then
      call line(out, ':ffc_first_values')            ! called by C before main
      if (runs_on_arm64) then
        call open_for_c(out)
      else
        call line(out, 'push t4')
        call line(out, 'push t5')
        call line(out, 'push t6')
        call line(out, 'push t7')
      end if
      call line(out, 'set t6 0')
      call write_name(out, 'call ', first_values, '')
      if (runs_on_arm64) then
        call close_for_c(out)
      else
        call line(out, 'pop t7')
        call line(out, 'pop t6')
        call line(out, 'pop t5')
        call line(out, 'pop t4')
        call line(out, 'return')
      end if
      call line(out, '.init ffc_first_values')
    end if
    do i = 1, exports
      call write_name(rows, '03 >', exported(i), '.twin')
      if (export_name(i) > 0) call write_row_name(export_name(i), '')
      if (export_name(i) == 0) call write_row_name(symbol(export_of(i))%name, '_')
    end do
    do i = 1, directs
      s = direct_of(i)
      call write_name(rows, '03 >', int(symbol(s)%place), '')
      call write_direct_name(rows, s, int(symbol(s)%place), .true.)
      call line(rows, ' 00')
      call write_name(rows, '03 >', int(symbol(s)%place), '')
      call write_direct_name(rows, s, int(symbol(s)%place), .false.)
      call line(rows, ' 00')
    end do
    if (start > 0) then
      call write_name(rows, '03 >', start, '')
      call line(rows, '"ffc.program" 00')
    end if
    call line(out, ':c_names')
    call put_buffer(out, rows)
    call line(out, '00')
  end subroutine write_object_calls

  subroutine write_c_calls(out, has_program)
    type(buffer), intent(inout) :: out
    logical, intent(in) :: has_program               ! otherwise it is a library
    integer :: i, k
    call write_all_calls(out)
    call write_chosen_functions(out)
    call line(out, ':c_twins')                       ! distances to a procedure and its twin
    do i = 1, twins
      if (.not. is_reachable(twin_name(i))) cycle
      call write_name(out, '>', twin_name(i), '')
      call write_name(out, '>', twin_name(i), '.twin')
    end do
    call line(out, '00 00 00 00')
    call line(out, ':c_bridges')                     ! distances to a bridge and to the word that leads to its C function
    do i = 1, calls
      k = int(symbol(outside(i))%place)
      if (is_inside(i) .or. .not. is_reachable(k)) cycle
      call write_name(out, '>', k, '')
      call write_name(out, '>', k, '.place')
    end do
    call line(out, '00 00 00 00')
    do i = 1, exports
      call write_name(rows, '03 >', exported(i), '.twin')
      if (export_name(i) > 0) call write_row_name(export_name(i), '')
      if (export_name(i) == 0) call write_row_name(symbol(export_of(i))%name, '_')
    end do
    call line(out, ':c_has_program')
    if (has_program) call line(out, '01 00 00 00')
    if (.not. has_program) call line(out, '00 00 00 00')
    call line(out, ':c_has_memory')
    if (data_count > 0) call line(out, '01 00 00 00')
    if (data_count == 0) call line(out, '00 00 00 00')
    call write_c_data(rows)
    call line(out, ':c_names')
    call put_buffer(out, foreign_rows)
    call put_buffer(out, rows)
    if (has_program) then
      call line(out, '03 >c_main')
      call line(out, '"main" 00')
    else
      call line(out, '06 >c_main')
      call line(out, '00')
    end if
    call line(out, '02 >c_library_end.data')
    call line(out, '00')
    call line(out, '01 >c_pthread_create.place')
    call line(out, '"pthread_create" 00')
    call line(out, '02 >c_thread_start.data')
    call line(out, '00')
    call line(out, '01 >c_atexit.place')
    call line(out, '"atexit" 00')
    call line(out, '02 >c_main.data')
    call line(out, '00')
    call line(out, '0a >c_main.memory')
    call line(out, '00')
    call line(out, '01 >c_exit.place')
    call line(out, '"exit" 00')
    call line(out, '01 >c_malloc.place')
    call line(out, '"malloc" 00')
    call line(out, '01 >c_aligned_alloc.place')
    call line(out, '"aligned_alloc" 00')
    call line(out, '01 >c_free.place')
    call line(out, '"free" 00')
    call line(out, '04 >c_thread.place')
    call line(out, '00')
    call line(out, '01 >c_environ.place')
    call line(out, '"environ" 00')
    call line(out, '00')
  end subroutine write_c_calls

  subroutine write_row_name(name, behind)
    integer, intent(in) :: name
    character(len=*), intent(in) :: behind
    call put_byte_to(rows, 34)
    call put_name(rows, spelling, name)
    call put_text(rows, behind)
    call put_byte_to(rows, 34)
    call line(rows, ' 00')
  end subroutine write_row_name

end module c_calls
