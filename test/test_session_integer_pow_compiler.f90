! fo: dispatcher
module ffc_case_test_session_integer_pow_compiler
    implicit none
    private
    public :: case_test_session_integer_pow_compiler
    interface
        subroutine case_test_session_integer_pow_compiler()
        end subroutine case_test_session_integer_pow_compiler
    end interface
end module ffc_case_test_session_integer_pow_compiler

subroutine case_test_session_integer_pow_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output, &
        expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session integer power compiler test ==='

    all_passed = .true.
    if (.not. test_integer_pow_zero_is_one()) all_passed = .false.
    if (.not. test_integer_pow_one_is_identity()) all_passed = .false.
    if (.not. test_integer_pow_small()) all_passed = .false.
    if (.not. test_integer_pow_variable_base()) all_passed = .false.
    if (.not. test_integer_pow_runtime_exponent()) all_passed = .false.
    if (.not. test_integer_quotient_in_real_context()) all_passed = .false.
    if (.not. test_integer8_pow_and_literals()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: integer ** and integer quotients keep integer semantics'

contains

    logical function test_integer_pow_zero_is_one()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: x'//new_line('a')// &
            'x = 5 ** 0'//new_line('a')// &
            'stop x'//new_line('a')// &
            'end program main'

        test_integer_pow_zero_is_one = expect_exit_status( &
            source, 1, &
            scratch_path('ffc_session_pow_zero_test'))
    end function test_integer_pow_zero_is_one

    logical function test_integer_pow_one_is_identity()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: x'//new_line('a')// &
            'x = 7 ** 1'//new_line('a')// &
            'stop x'//new_line('a')// &
            'end program main'

        test_integer_pow_one_is_identity = expect_exit_status( &
            source, 7, &
            scratch_path('ffc_session_pow_one_test'))
    end function test_integer_pow_one_is_identity

    logical function test_integer_pow_small()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: x'//new_line('a')// &
            'x = 2 ** 5'//new_line('a')// &
            'stop x'//new_line('a')// &
            'end program main'

        test_integer_pow_small = expect_exit_status( &
            source, 32, &
            scratch_path('ffc_session_pow_small_test'))
    end function test_integer_pow_small

    logical function test_integer_pow_variable_base()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: b'//new_line('a')// &
            'integer :: x'//new_line('a')// &
            'b = 3'//new_line('a')// &
            'x = b ** 3'//new_line('a')// &
            'stop x'//new_line('a')// &
            'end program main'

        test_integer_pow_variable_base = expect_exit_status( &
            source, 27, &
            scratch_path('ffc_session_pow_varbase_test'))
    end function test_integer_pow_variable_base

    logical function test_integer_pow_runtime_exponent()
        ! A negative exponent is 1/(x**|n|) in integer division
        ! (F2018 10.1.5.2.2). A real destination converts the integer power.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: j, n, k'//new_line('a')// &
            '  real :: r'//new_line('a')// &
            '  j = 2'//new_line('a')// &
            '  n = 4'//new_line('a')// &
            '  print *, 3**n, (-2)**n, 2**(-1), (-1)**(-3), (-1)**(-4)'// &
            new_line('a')// &
            '  k = 0'//new_line('a')// &
            '  do n = 0, 5'//new_line('a')// &
            '    k = k + 2**n'//new_line('a')// &
            '  end do'//new_line('a')// &
            '  r = j**n'//new_line('a')// &
            '  print *, k, r'//new_line('a')// &
            'end program main'

        test_integer_pow_runtime_exponent = expect_output(source, &
            '          81          16           0          -1           1'// &
            new_line('a')//'          63   64.0000000    '//new_line('a'), &
            scratch_path('ffc_session_pow_runtime_test'))
    end function test_integer_pow_runtime_exponent

    logical function test_integer_quotient_in_real_context()
        ! i / j with integer operands truncates before the real conversion.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: i, j'//new_line('a')// &
            '  real :: r'//new_line('a')// &
            '  double precision :: d'//new_line('a')// &
            '  i = 7'//new_line('a')// &
            '  j = 2'//new_line('a')// &
            '  r = i / j'//new_line('a')// &
            '  d = mod(i, 4) / j + 0.5d0'//new_line('a')// &
            '  print *, r, d'//new_line('a')// &
            'end program main'

        test_integer_quotient_in_real_context = expect_output(source, &
            '   3.00000000       1.5000000000000000     '//new_line('a'), &
            scratch_path('ffc_session_int_quotient_real_test'))
    end function test_integer_quotient_in_real_context

    logical function test_integer8_pow_and_literals()
        ! integer(8) powers wrap modulo 2**64 and a kind-suffixed literal
        ! makes its expression integer(8).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer, parameter :: ik = selected_int_kind(18)'//new_line('a')// &
            '  integer(ik) :: n, m'//new_line('a')// &
            '  integer :: i'//new_line('a')// &
            '  i = 3'//new_line('a')// &
            '  m = -2_ik'//new_line('a')// &
            '  n = 2_ik**40'//new_line('a')// &
            '  print *, n, m**i, 3_ik**i, 2_ik**(-1), (-1_ik)**i, n**2'// &
            new_line('a')// &
            '  print *, 3_8 + i, 5_8, i + 4000000000_8'//new_line('a')// &
            'end program main'

        test_integer8_pow_and_literals = &
            expect_output_matches_gfortran(source, 'integer8_pow_and_literals')
    end function test_integer8_pow_and_literals

end subroutine case_test_session_integer_pow_compiler
