! fo: dispatcher
module ffc_case_test_session_integer_intrinsic_compiler
    implicit none
    private
    public :: case_test_session_integer_intrinsic_compiler
    interface
        subroutine case_test_session_integer_intrinsic_compiler()
        end subroutine case_test_session_integer_intrinsic_compiler
    end interface
end module ffc_case_test_session_integer_intrinsic_compiler

subroutine case_test_session_integer_intrinsic_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output, &
        expect_error_contains, expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session scalar intrinsic compiler test ==='

    all_passed = .true.
    if (.not. test_integer_intrinsic_values()) all_passed = .false.
    if (.not. test_integer_mod_intrinsic()) all_passed = .false.
    if (.not. test_integer_iand_intrinsic()) all_passed = .false.
    if (.not. test_integer_ior_intrinsic()) all_passed = .false.
    if (.not. test_integer_ieor_intrinsic()) all_passed = .false.
    if (.not. test_integer_not_intrinsic()) all_passed = .false.
    if (.not. test_integer_ishft_left_literal()) all_passed = .false.
    if (.not. test_integer_ishft_right_literal()) all_passed = .false.
    if (.not. test_integer_ishftc_rotates()) all_passed = .false.
    if (.not. test_integer_sign_positive()) all_passed = .false.
    if (.not. test_integer_sign_negative()) all_passed = .false.
    if (.not. test_integer_sign_zero_sign()) all_passed = .false.
    if (.not. test_int_truncates_toward_zero()) all_passed = .false.
    if (.not. test_nint_rounds_half_away()) all_passed = .false.
    if (.not. test_floor_negative()) all_passed = .false.
    if (.not. test_floor_kind_argument()) all_passed = .false.
    if (.not. test_ceiling_positive()) all_passed = .false.
    if (.not. test_real_intrinsic_values()) all_passed = .false.
    if (.not. test_real_conversion_intrinsic()) all_passed = .false.
    if (.not. test_unsupported_intrinsic_diagnostic()) all_passed = .false.
    if (.not. test_real_modulo_sign_of_divisor()) all_passed = .false.
    if (.not. test_double_remainder_matches_gfortran()) all_passed = .false.
    if (.not. test_user_function_shadowing()) all_passed = .false.
    if (.not. test_integer_modulo_positive()) all_passed = .false.
    if (.not. test_integer_modulo_negative_divisor()) all_passed = .false.
    if (.not. test_integer_dim_positive()) all_passed = .false.
    if (.not. test_integer_dim_zero()) all_passed = .false.
    if (.not. test_bit_model_intrinsics()) all_passed = .false.
    if (.not. test_integer8_intrinsic_results()) all_passed = .false.
    if (.not. test_numeric_inquiry_intrinsics()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: scalar intrinsics lower through direct LIRIC session'

contains

    logical function test_integer_intrinsic_values()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  integer :: y'//new_line('a')// &
            '  x = abs(0 - 7)'//new_line('a')// &
            '  y = min(x, 9, 4) + max(1, 2, 3)'//new_line('a')// &
            '  stop y'//new_line('a')// &
            'end program main'

        test_integer_intrinsic_values = expect_exit_status( &
            source, 7, &
            scratch_path('ffc_session_integer_intrinsic_test'))
    end function test_integer_intrinsic_values

    logical function test_integer_mod_intrinsic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a'//new_line('a')// &
            '  integer :: b'//new_line('a')// &
            '  a = 17'//new_line('a')// &
            '  b = 5'//new_line('a')// &
            '  stop mod(a, b) + mod(-7, 3)'// &
            new_line('a')// &
            'end program main'

        test_integer_mod_intrinsic = expect_exit_status( &
            source, 1, &
            scratch_path('ffc_session_integer_mod_test'))
    end function test_integer_mod_intrinsic

    logical function test_integer_iand_intrinsic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = iand(12, 10)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_integer_iand_intrinsic = expect_exit_status( &
            source, 8, &
            scratch_path('ffc_session_integer_iand_test'))
    end function test_integer_iand_intrinsic

    logical function test_integer_ior_intrinsic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = ior(12, 10)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_integer_ior_intrinsic = expect_exit_status( &
            source, 14, &
            scratch_path('ffc_session_integer_ior_test'))
    end function test_integer_ior_intrinsic

    logical function test_integer_ieor_intrinsic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = ieor(12, 10)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_integer_ieor_intrinsic = expect_exit_status( &
            source, 6, &
            scratch_path('ffc_session_integer_ieor_test'))
    end function test_integer_ieor_intrinsic

    logical function test_integer_not_intrinsic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = abs(not(0))'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        ! not(0) == -1, abs(-1) == 1
        test_integer_not_intrinsic = expect_exit_status( &
            source, 1, &
            scratch_path('ffc_session_integer_not_test'))
    end function test_integer_not_intrinsic

    logical function test_integer_ishft_left_literal()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = ishft(1, 4)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_integer_ishft_left_literal = expect_exit_status( &
            source, 16, &
            scratch_path('ffc_session_integer_ishft_left_test'))
    end function test_integer_ishft_left_literal

    logical function test_integer_ishft_right_literal()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = ishft(16, -4)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_integer_ishft_right_literal = expect_exit_status( &
            source, 1, &
            scratch_path('ffc_session_integer_ishft_right_test'))
    end function test_integer_ishft_right_literal

    logical function test_integer_ishftc_rotates()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = ishftc(3, 2)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        ! 3 (0b11) rotated left by 2 within 32 bits == 12 (0b1100)
        test_integer_ishftc_rotates = expect_exit_status( &
            source, 12, &
            scratch_path('ffc_session_integer_ishftc_test'))
    end function test_integer_ishftc_rotates

    logical function test_integer_sign_positive()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = sign(7, 3)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_integer_sign_positive = expect_exit_status( &
            source, 7, &
            scratch_path('ffc_session_integer_sign_pos_test'))
    end function test_integer_sign_positive

    logical function test_integer_sign_negative()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = sign(7, -3)'//new_line('a')// &
            '  stop abs(x)'//new_line('a')// &
            'end program main'

        ! sign(7, -3) == -7; abs gives 7 (stop needs a non-negative code)
        test_integer_sign_negative = expect_exit_status( &
            source, 7, &
            scratch_path('ffc_session_integer_sign_neg_test'))
    end function test_integer_sign_negative

    logical function test_integer_sign_zero_sign()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = sign(7, 0)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        ! Fortran: a zero second argument is treated as a positive sign
        test_integer_sign_zero_sign = expect_exit_status( &
            source, 7, &
            scratch_path('ffc_session_integer_sign_zero_test'))
    end function test_integer_sign_zero_sign

    logical function test_int_truncates_toward_zero()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = int(5.7) - int(-5.7)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        ! int(5.7) == 5, int(-5.7) == -5, difference == 10
        test_int_truncates_toward_zero = expect_exit_status( &
            source, 10, &
            scratch_path('ffc_session_int_trunc_test'))
    end function test_int_truncates_toward_zero

    logical function test_nint_rounds_half_away()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = nint(2.5) - nint(-2.5)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        ! nint(2.5) == 3, nint(-2.5) == -3, difference == 6
        test_nint_rounds_half_away = expect_exit_status( &
            source, 6, &
            scratch_path('ffc_session_nint_test'))
    end function test_nint_rounds_half_away

    logical function test_floor_negative()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = abs(floor(-1.5))'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        ! floor(-1.5) == -2, abs == 2
        test_floor_negative = expect_exit_status( &
            source, 2, &
            scratch_path('ffc_session_floor_test'))
    end function test_floor_negative

    logical function test_floor_kind_argument()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer(8) :: wide'//new_line('a')// &
            '  integer :: narrow'//new_line('a')// &
            '  wide = floor(-3.5, kind=8)'//new_line('a')// &
            '  narrow = floor(-3.5, kind=4)'//new_line('a')// &
            '  if (wide /= -4_8) error stop 1'//new_line('a')// &
            '  if (narrow /= -4) error stop 2'//new_line('a')// &
            '  stop abs(narrow)'//new_line('a')// &
            'end program main'

        ! The optional KIND selects i64 only for KIND=8; default/KIND=4 stays i32.
        test_floor_kind_argument = expect_exit_status( &
            source, 4, scratch_path('ffc_session_floor_kind_test'))
    end function test_floor_kind_argument

    logical function test_ceiling_positive()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = ceiling(1.5)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_ceiling_positive = expect_exit_status( &
            source, 2, &
            scratch_path('ffc_session_ceiling_test'))
    end function test_ceiling_positive

    logical function test_real_intrinsic_values()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  x = abs(0.0 - 2.5) '// &
            '+ min(3.5, 1.25, 2.0) '// &
            '+ max(0.5, 4.25)'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            'end program main'

        test_real_intrinsic_values = expect_output( &
            source, '   8.00000000    '//new_line('a'), &
            scratch_path('ffc_session_real_intrinsic_test'))
    end function test_real_intrinsic_values

    logical function test_real_conversion_intrinsic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: i'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  i = 4'//new_line('a')// &
            '  x = real(i) + 1.5'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            'end program main'

        test_real_conversion_intrinsic = expect_output( &
            source, '   5.50000000    '//new_line('a'), &
            scratch_path('ffc_session_real_conversion_test'))
    end function test_real_conversion_intrinsic

    logical function test_unsupported_intrinsic_diagnostic()
        ! verify that a genuinely unsupported integer intrinsic still errors
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  stop dshiftl(1, 2, 3)'//new_line('a')// &
            'end program main'

        test_unsupported_intrinsic_diagnostic = expect_error_contains( &
            source, 'unsupported', &
            scratch_path('ffc_session_unsupported_intrinsic_test'))
    end function test_unsupported_intrinsic_diagnostic

    logical function test_real_modulo_sign_of_divisor()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  if (modulo(-8.0, -5.0) /= -3.0) error stop 1'//new_line('a')// &
            '  if (modulo(-8.0, 5.0) /= 2.0) error stop 2'//new_line('a')// &
            '  if (modulo(8.0, -5.0) /= -2.0) error stop 3'//new_line('a')// &
            '  if (modulo(8.0, 5.0) /= 3.0) error stop 4'//new_line('a')// &
            'end program main'

        test_real_modulo_sign_of_divisor = expect_exit_status( &
            source, 0, scratch_path('ffc_session_real_modulo_test'))
    end function test_real_modulo_sign_of_divisor

    logical function test_double_remainder_matches_gfortran()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  print *, mod(-8.5d0, 5.0d0), modulo(-8.5d0, 5.0d0)'// &
            new_line('a')// &
            '  print *, mod(8.5d0, -5.0d0), modulo(8.5d0, -5.0d0)'// &
            new_line('a')// &
            'end program main'

        test_double_remainder_matches_gfortran = &
            expect_output_matches_gfortran(source, 'double_remainder_intrinsics')
    end function test_double_remainder_matches_gfortran

    logical function test_user_function_shadowing()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = min(2, 3)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function min(a, b)'//new_line('a')// &
            '    integer, intent(in) :: a, b'//new_line('a')// &
            '    min = a + b'//new_line('a')// &
            '  end function min'//new_line('a')// &
            'end program main'

        test_user_function_shadowing = expect_exit_status( &
            source, 5, &
            scratch_path('ffc_session_intrinsic_shadow_test'))
    end function test_user_function_shadowing

    logical function test_integer_modulo_positive()
        ! modulo(7, 3) == 1  (same as mod when both positive)
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = modulo(7, 3)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_integer_modulo_positive = expect_exit_status( &
            source, 1, scratch_path('ffc_session_integer_modulo_pos_test'))
    end function test_integer_modulo_positive

    logical function test_integer_modulo_negative_divisor()
        ! modulo(-7, 3) == 2  (result has sign of divisor, unlike mod)
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = modulo(-7, 3)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_integer_modulo_negative_divisor = expect_exit_status( &
            source, 2, scratch_path('ffc_session_integer_modulo_neg_test'))
    end function test_integer_modulo_negative_divisor

    logical function test_integer_dim_positive()
        ! dim(5, 2) == 3
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = dim(5, 2)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_integer_dim_positive = expect_exit_status( &
            source, 3, scratch_path('ffc_session_integer_dim_pos_test'))
    end function test_integer_dim_positive

    logical function test_integer_dim_zero()
        ! dim(2, 5) == 0  (negative difference clamped to zero)
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = dim(2, 5)'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_integer_dim_zero = expect_exit_status( &
            source, 0, scratch_path('ffc_session_integer_dim_zero_test'))
    end function test_integer_dim_zero

    ! F2018 16.9: counts, shifts and masks at the bit width of each kind,
    ! and BTEST as a printed logical.
    logical function test_bit_model_intrinsics()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: i'//new_line('a')// &
            '  integer(1) :: b'//new_line('a')// &
            '  integer(8) :: k'//new_line('a')// &
            '  i = 12'//new_line('a')// &
            '  b = 3_1'//new_line('a')// &
            '  k = 1099511627776_8'//new_line('a')// &
            '  print *, popcnt(i), poppar(i), leadz(i), trailz(i)'//new_line('a')// &
            '  print *, popcnt(k), leadz(k), trailz(k), leadz(b)'//new_line('a')// &
            '  print *, shiftl(i, i), shiftr(-8, 1), shifta(-8, 1)'// &
            new_line('a')// &
            '  print *, maskl(3), maskr(3), maskr(32), maskl(0)'//new_line('a')// &
            '  print *, btest(i, 2), btest(i, 0), btest(k, 40)'//new_line('a')// &
            'end program main'

        test_bit_model_intrinsics = &
            expect_output_matches_gfortran(source, 'bit_model_intrinsics')
    end function test_bit_model_intrinsics
    ! Elemental integer intrinsics return the kind of their arguments
    ! (16.9), so these print and compute as integer(8).
    logical function test_integer8_intrinsic_results()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: i'//new_line('a')// &
            '  integer(8) :: k, m'//new_line('a')// &
            '  i = 12'//new_line('a')// &
            '  k = 255_8'//new_line('a')// &
            '  m = -7_8'//new_line('a')// &
            '  print *, ishft(k, 40), iand(k, k), not(k), bit_size(k)'// &
            new_line('a')// &
            '  print *, abs(m), mod(k, 7_8), modulo(m, 3_8), sign(k, m)'// &
            new_line('a')// &
            '  print *, ibset(k, 40), ibits(k, 4, 4), ishftc(k, 2, 8)'// &
            new_line('a')// &
            '  print *, shiftl(k, 40), max(k, 1_8) * 2, iand(k, k) + 1'// &
            new_line('a')// &
            '  k = iand(k, 15_8) + ishft(k, 33) + i'//new_line('a')// &
            '  print *, k'//new_line('a')// &
            'end program main'

        test_integer8_intrinsic_results = &
            expect_output_matches_gfortran(source, 'integer8_intrinsic_results')
    end function test_integer8_intrinsic_results
    ! Numeric inquiry functions (16.9) of variables of several kinds.
    logical function test_numeric_inquiry_intrinsics()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer(8) :: n'//new_line('a')// &
            '  real(8) :: x'//new_line('a')// &
            '  real :: r'//new_line('a')// &
            '  n = 1'//new_line('a')// &
            '  x = 1.0d0'//new_line('a')// &
            '  r = 1.0'//new_line('a')// &
            '  print *, digits(x), digits(r), digits(1), digits(n)'//new_line('a')// &
            '  print *, precision(x), range(x), range(r), range(n), radix(x)'// &
            new_line('a')// &
            '  print *, maxexponent(x), minexponent(r), digits(x) + 1'// &
            new_line('a')// &
            '  print *, huge(n), huge(1_8), huge(n) - n, huge(1)'//new_line('a')// &
            'end program main'

        test_numeric_inquiry_intrinsics = &
            expect_output_matches_gfortran(source, 'numeric_inquiry_intrinsics')
    end function test_numeric_inquiry_intrinsics
end subroutine case_test_session_integer_intrinsic_compiler
