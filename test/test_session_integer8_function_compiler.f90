! fo: dispatcher
module ffc_case_test_session_integer8_function_compiler
    implicit none
    private
    public :: case_test_session_integer8_function_compiler
    interface
        subroutine case_test_session_integer8_function_compiler()
        end subroutine case_test_session_integer8_function_compiler
    end interface
end module ffc_case_test_session_integer8_function_compiler

subroutine case_test_session_integer8_function_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output
    implicit none
    save

    print *, '=== direct session integer(8) function compiler test ==='

    ! A non-contained integer(8) module function returns through the i64 ABI.
    ! The result exceeds 2**31, so a correct i64 path is required: an i32
    ! truncation would leave a different value and trip the error stop.
    if (.not. expect_exit_status( &
        'module m'//new_line('a')// &
        '  implicit none'//new_line('a')// &
        'contains'//new_line('a')// &
        '  integer(8) function scaled(a)'//new_line('a')// &
        '    integer(8), intent(in) :: a'//new_line('a')// &
        '    scaled = a * 2_8'//new_line('a')// &
        '  end function scaled'//new_line('a')// &
        'end module m'//new_line('a')// &
        'program main'//new_line('a')// &
        '  use m'//new_line('a')// &
        '  implicit none'//new_line('a')// &
        '  integer(8) :: r'//new_line('a')// &
        '  r = scaled(2000000000_8)'//new_line('a')// &
        '  if (r /= 4000000000_8) error stop 3'//new_line('a')// &
        'end program main', 0, &
        scratch_path('ffc_session_integer8_fn_test'))) stop 1

    ! PRINT of an integer(8) function result, alone and inside an expression,
    ! formats the full i64 value.
    if (.not. expect_output( &
        'module m'//new_line('a')// &
        'contains'//new_line('a')// &
        '  integer(8) function big(k)'//new_line('a')// &
        '    integer(8), value :: k'//new_line('a')// &
        '    big = k * 3_8'//new_line('a')// &
        '  end function big'//new_line('a')// &
        'end module m'//new_line('a')// &
        'program main'//new_line('a')// &
        '  use m'//new_line('a')// &
        '  print *, big(5000000000_8)'//new_line('a')// &
        '  print *, big(5000000000_8) + 1, 2'//new_line('a')// &
        'end program main', &
        '          15000000000'//new_line('a')// &
        '          15000000001           2'//new_line('a'), &
        scratch_path('ffc_session_integer8_fn_print_test'))) stop 2

    print *, 'PASS: integer(8) module function lowers through the i64 ABI'
end subroutine case_test_session_integer8_function_compiler
