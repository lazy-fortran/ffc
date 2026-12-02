! fo: dispatcher
module ffc_case_test_session_internal_read_compiler
    implicit none
    private
    public :: case_test_session_internal_read_compiler
    interface
        subroutine case_test_session_internal_read_compiler()
        end subroutine case_test_session_internal_read_compiler
    end interface
end module ffc_case_test_session_internal_read_compiler

subroutine case_test_session_internal_read_compiler()
    ! Internal read: read (buf, fmt) value parses an integer from a character
    ! variable. The parsed value is returned as the process exit status.
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session internal read compiler test ==='

    all_passed = .true.
    if (.not. test_internal_read_from_padded_string()) all_passed = .false.
    if (.not. test_internal_read_from_minimal_string()) all_passed = .false.
    if (.not. test_internal_read_real()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: internal read lowers through direct LIRIC session'

contains

    logical function test_internal_read_from_padded_string()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=20) :: buf'//new_line('a')// &
            '  integer :: v'//new_line('a')// &
            "  buf = '   42'"//new_line('a')// &
            "  read (buf, '(I5)') v"//new_line('a')// &
            '  stop v'//new_line('a')// &
            'end program main'

        test_internal_read_from_padded_string = expect_exit_status( &
            source, 42, scratch_path('ffc_iread_i5_test'))
    end function test_internal_read_from_padded_string

    logical function test_internal_read_from_minimal_string()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=20) :: buf'//new_line('a')// &
            '  integer :: v'//new_line('a')// &
            "  buf = '42'"//new_line('a')// &
            "  read (buf, '(I0)') v"//new_line('a')// &
            '  stop v'//new_line('a')// &
            'end program main'

        test_internal_read_from_minimal_string = expect_exit_status( &
            source, 42, scratch_path('ffc_iread_i0_test'))
    end function test_internal_read_from_minimal_string

    logical function test_internal_read_real()
        ! F editing on input: an explicit point overrides d, and without one
        ! the last d digits are the fraction (F2018 13.7.2.3.2).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=20) :: buf'//new_line('a')// &
            '  real :: x, y'//new_line('a')// &
            "  buf = '1.5  12345'"//new_line('a')// &
            "  read (buf, '(F5.2,F5.2)') x, y"//new_line('a')// &
            "  print '(f6.2,1x,f7.2)', x, y"//new_line('a')// &
            'end program main'

        test_internal_read_real = expect_output(source, &
            '  1.50  123.45'//new_line('a'), scratch_path('ffc_iread_real_test'))
    end function test_internal_read_real

end subroutine case_test_session_internal_read_compiler
