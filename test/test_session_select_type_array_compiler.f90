! fo: dispatcher
module ffc_case_test_session_select_type_array_compiler
    implicit none
    private
    public :: case_test_session_select_type_array_compiler
    interface
        subroutine case_test_session_select_type_array_compiler()
        end subroutine case_test_session_select_type_array_compiler
    end interface
end module ffc_case_test_session_select_type_array_compiler

subroutine case_test_session_select_type_array_compiler()
    ! Positive behavioural oracle for SELECT TYPE on a polymorphic derived
    ! array section.  The gfortran result is compared at runtime so shape,
    ! dynamic type, and inherited/extension components are all checked.
    use fortfront_compiler, only: compiler_frontend_options_t, &
        compiler_frontend_result_t, compile_frontend_from_string, &
        INPUT_MODE_STANDARD
    use session_program_lowering, only: lower_program_to_liric_exe
    use ffc_test_support, only: scratch_path
    implicit none
    save

    print *, '=== SELECT TYPE polymorphic array section test ==='
    if (.not. test_array_section()) stop 1
    print *, 'PASS: SELECT TYPE narrows a polymorphic array section'

contains

    logical function test_array_section()
        character(len=*), parameter :: source = &
            'module probe_m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            '  type, extends(base_t) :: child_t'//new_line('a')// &
            '    integer :: y'//new_line('a')// &
            '  end type child_t'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine inspect(section)'//new_line('a')// &
            '    class(base_t), intent(in) :: section(:)'//new_line('a')// &
            '    select type (n => section)'//new_line('a')// &
            '    type is (child_t)'//new_line('a')// &
            '      print *, size(n), n(1)%x, n(1)%y, n(2)%x, n(2)%y'// &
            new_line('a')// &
            '    class default'//new_line('a')// &
            '      error stop ''wrong dynamic type'''//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine inspect'//new_line('a')// &
            'end module probe_m'//new_line('a')// &
            'program probe_poly_section'//new_line('a')// &
            '  use probe_m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(child_t) :: values(4)'//new_line('a')// &
            '  values%x = [10, 20, 30, 40]'//new_line('a')// &
            '  values%y = [11, 21, 31, 41]'//new_line('a')// &
            '  call inspect(values(2:3))'//new_line('a')// &
            'end program probe_poly_section'
        type(compiler_frontend_options_t) :: options
        type(compiler_frontend_result_t) :: frontend_result
        character(len=:), allocatable :: error_msg
        character(len=:), allocatable :: base, src, exe, ref, ffc_out, ref_out
        integer :: unit, exit_stat, status

        test_array_section = .false.
        base = scratch_path('ffc_select_type_array_section')
        src = base//'.f90'
        exe = base//'.ffc'
        ref = base//'.gf'
        ffc_out = base//'.ffc.out'
        ref_out = base//'.gf.out'

        options = compiler_frontend_options_t()
        options%run_semantics = .true.
        options%input_mode = INPUT_MODE_STANDARD
        call compile_frontend_from_string(source, frontend_result, options)
        if (.not. frontend_result%success()) then
            print *, 'FAIL: FortFront rejected SELECT TYPE array source: ', &
                trim(frontend_result%diagnostic_text)
            return
        end if
        call lower_program_to_liric_exe(frontend_result%arena, &
            frontend_result%root_index, exe, error_msg)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: ffc lowering failed: ', trim(error_msg)
            return
        end if

        open (newunit=unit, file=src, status='replace', action='write')
        write (unit, '(A)') source
        close (unit)
        call execute_command_line('gfortran -w '//src//' -o '//ref, &
            exitstat=exit_stat)
        if (exit_stat /= 0) then
            print *, 'FAIL: gfortran rejected SELECT TYPE array source'
            return
        end if
        call execute_command_line(exe//' > '//ffc_out//' 2>&1', &
            exitstat=exit_stat)
        if (exit_stat /= 0) then
            print *, 'FAIL: ffc executable failed'
            return
        end if
        call execute_command_line(ref//' > '//ref_out//' 2>&1', &
            exitstat=exit_stat)
        if (exit_stat /= 0) then
            print *, 'FAIL: gfortran executable failed'
            return
        end if
        call execute_command_line('diff '//ffc_out//' '//ref_out// &
            ' > /dev/null 2>&1', exitstat=status)
        if (status /= 0) then
            print *, 'FAIL: ffc output differs from gfortran'
            call execute_command_line('diff '//ffc_out//' '//ref_out)
            return
        end if
        call execute_command_line('rm -f '//src//' '//exe//' '//ref//' '// &
            ffc_out//' '//ref_out)
        test_array_section = .true.
    end function test_array_section

end subroutine case_test_session_select_type_array_compiler
