! fo: dispatcher
module ffc_case_test_session_complex_function_result_compiler
    implicit none
    private
    public :: case_test_session_complex_function_result_compiler
    interface
        subroutine case_test_session_complex_function_result_compiler()
        end subroutine case_test_session_complex_function_result_compiler
    end interface
end module ffc_case_test_session_complex_function_result_compiler

subroutine case_test_session_complex_function_result_compiler()
    use ffc_test_support, only: scratch_path
    ! Verify contained functions returning complex(4)/complex(8) lower through
    ! the sret result ABI and print byte-for-byte like gfortran (#266 E5).
    use session_program_lowering, only: lower_program_to_liric_exe
    use fortfront_compiler, only: compiler_frontend_options_t, &
        compiler_frontend_result_t, &
        compile_frontend_from_string, &
        INPUT_MODE_STANDARD
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session complex function result test ==='

    all_passed = .true.

    ! complex(4) result from a literal
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  print *, make_c()'//new_line('a')// &
        'contains'//new_line('a')// &
        '  function make_c() result(z)'//new_line('a')// &
        '    complex :: z'//new_line('a')// &
        '    z = (1.0, 2.0)'//new_line('a')// &
        '  end function make_c'//new_line('a')// &
        'end program main', &
        'c4_result')) all_passed = .false.

    ! complex(4) result with a negative imaginary part
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  print *, make_c()'//new_line('a')// &
        'contains'//new_line('a')// &
        '  function make_c() result(z)'//new_line('a')// &
        '    complex :: z'//new_line('a')// &
        '    z = (3.5, -1.25)'//new_line('a')// &
        '  end function make_c'//new_line('a')// &
        'end program main', &
        'c4_result_neg')) all_passed = .false.

    ! complex(8) result from a double-precision literal
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  print *, make_c()'//new_line('a')// &
        'contains'//new_line('a')// &
        '  function make_c() result(z)'//new_line('a')// &
        '    complex(8) :: z'//new_line('a')// &
        '    z = (3.5d0, -1.25d0)'//new_line('a')// &
        '  end function make_c'//new_line('a')// &
        'end program main', &
        'c8_result')) all_passed = .false.

    ! Different contained functions may use the same RESULT name.  The second
    ! function's explicit complex(8) body declaration controls its sret kind.
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex :: a'//new_line('a')// &
        '  complex(8) :: b'//new_line('a')// &
        '  a = (3.0, 4.0)'//new_line('a')// &
        '  b = (1.0d0, 2.0d0)'//new_line('a')// &
        '  print *, id4(a), id8(b)'//new_line('a')// &
        'contains'//new_line('a')// &
        '  function id4(v) result(z)'//new_line('a')// &
        '    complex, intent(in) :: v'//new_line('a')// &
        '    complex :: z'//new_line('a')// &
        '    z = v'//new_line('a')// &
        '  end function id4'//new_line('a')// &
        '  function id8(v) result(z)'//new_line('a')// &
        '    complex(8), intent(in) :: v'//new_line('a')// &
        '    complex(8) :: z'//new_line('a')// &
        '    z = v'//new_line('a')// &
        '  end function id8'//new_line('a')// &
        'end program main', &
        'two_complex_result_kinds')) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: complex(4)/complex(8) function results lower through '// &
        'direct LIRIC session'

contains

    logical function matches_gfortran(source, stem)
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: stem
        type(compiler_frontend_options_t) :: options
        type(compiler_frontend_result_t) :: frontend_result
        character(len=:), allocatable :: error_msg
        character(len=:), allocatable :: base, src, exe, ref, ffc_out, ref_out
        integer :: unit, exit_stat, status

        matches_gfortran = .false.
        base = scratch_path('ffc_cxfn_')//trim(stem)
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
            print *, 'FAIL[', trim(stem), ']: FortFront rejected source: ', &
                trim(frontend_result%diagnostic_text)
            return
        end if

        call lower_program_to_liric_exe(frontend_result%arena, &
            frontend_result%root_index, exe, error_msg)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL[', trim(stem), ']: ffc lowering failed: ', trim(error_msg)
            return
        end if

        open (newunit=unit, file=src, status='replace', action='write')
        write (unit, '(A)') source
        close (unit)
        call execute_command_line('gfortran -ffree-line-length-none -w '//src//' -o '//ref, &
            exitstat=exit_stat)
        if (exit_stat /= 0) then
            print *, 'FAIL[', trim(stem), ']: gfortran rejected source'
            return
        end if

        call execute_command_line(exe//' > '//ffc_out//' 2>&1', exitstat=exit_stat)
        call execute_command_line(ref//' > '//ref_out//' 2>&1', exitstat=exit_stat)
        call execute_command_line('diff '//ffc_out//' '//ref_out// &
            ' > /dev/null 2>&1', exitstat=status)
        if (status /= 0) then
            print *, 'FAIL[', trim(stem), ']: ffc output differs from gfortran'
            call execute_command_line('diff '//ffc_out//' '//ref_out)
            return
        end if
        call execute_command_line('rm -f '//src//' '//exe//' '//ref// &
            ' '//ffc_out//' '//ref_out)
        matches_gfortran = .true.
    end function matches_gfortran

end subroutine case_test_session_complex_function_result_compiler
