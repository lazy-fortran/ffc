! fo: dispatcher
module ffc_case_test_session_intrinsic_dispatch_compiler
    implicit none
    private
    public :: case_test_session_intrinsic_dispatch_compiler
    interface
        subroutine case_test_session_intrinsic_dispatch_compiler()
        end subroutine case_test_session_intrinsic_dispatch_compiler
    end interface
end module ffc_case_test_session_intrinsic_dispatch_compiler

subroutine case_test_session_intrinsic_dispatch_compiler()
    !! Independent GNU-output oracle for scalar intrinsic result kinds (#453).
    use ffc_test_support, only: scratch_path, expect_error_contains, expect_exit_status, &
        expect_output
    implicit none
    save
    logical :: ok

    ok = .true.
    if (.not. test_legacy_integer_conversions()) ok = .false.
    if (.not. test_legacy_real_conversions()) ok = .false.
    if (.not. test_legacy_conversion_arity()) ok = .false.
    if (.not. test_legacy_real_conversion_checks()) ok = .false.
    if (.not. test_legacy_conversion_type()) ok = .false.
    if (.not. test_legacy_conversion_kind_type()) ok = .false.
    if (.not. test_legacy_conversion_shadowing()) ok = .false.
    if (.not. test_real_kind8_of_complex4()) ok = .false.
    if (.not. test_real_kind4_of_complex8()) ok = .false.
    if (.not. test_real_no_kind_keeps_component_width()) ok = .false.
    if (.not. test_aimag_keeps_component_width()) ok = .false.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '  complex :: z'//new_line('a')// &
        '  real(8) :: r'//new_line('a')// &
        '  z = (3.5, 4.0)'//new_line('a')// &
        '  r = real(z, kind=8)'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        '   3.5000000000000000     '//new_line('a'), &
        scratch_path('ffc_probe_real_k8'))) ok = .false.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '  complex(8) :: z'//new_line('a')// &
        '  real :: r'//new_line('a')// &
        '  z = (3.5d0, 4.0d0)'//new_line('a')// &
        '  r = real(z, kind=4)'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        '   3.50000000    '//new_line('a'), &
        scratch_path('ffc_probe_real_k4'))) ok = .false.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '  complex(8) :: z'//new_line('a')// &
        '  real(8) :: r'//new_line('a')// &
        '  z = (3.5d0, 4.0d0)'//new_line('a')// &
        '  r = real(z)'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        '   3.5000000000000000     '//new_line('a'), &
        scratch_path('ffc_probe_real_default'))) ok = .false.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '  complex :: z'//new_line('a')// &
        '  real :: r'//new_line('a')// &
        '  z = (3.5, 4.25)'//new_line('a')// &
        '  r = aimag(z)'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        '   4.25000000    '//new_line('a'), &
        scratch_path('ffc_probe_aimag'))) ok = .false.

    if (.not. ok) stop 1
    print *, 'PASS: typed scalar conversion and complex component kinds'

contains

    logical function test_legacy_integer_conversions()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer(1) :: i1 = 1_1'//new_line('a')// &
            '  integer(2) :: i2 = 2_2'//new_line('a')// &
            '  integer(4) :: i4 = 4_4'//new_line('a')// &
            '  integer(8) :: i8 = 8_8'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  real(8) :: d'//new_line('a')// &
            '  if (float(i1) /= 1.0) stop 1'//new_line('a')// &
            '  if (float(i2) /= 2.0) stop 2'//new_line('a')// &
            '  if (float(i4) /= 4.0) stop 3'//new_line('a')// &
            '  if (float(i8) /= 8.0) stop 4'//new_line('a')// &
            '  if (dfloat(i1) /= 1.0d0) stop 5'//new_line('a')// &
            '  if (dfloat(i2) /= 2.0d0) stop 6'//new_line('a')// &
            '  if (dfloat(i4) /= 4.0d0) stop 7'//new_line('a')// &
            '  if (dfloat(i8) /= 8.0d0) stop 8'//new_line('a')// &
            '  if (kind(float(i8)) /= kind(1.0)) stop 9'//new_line('a')// &
            '  if (kind(dfloat(i4)) /= kind(1.0_8)) stop 10'//new_line('a')// &
            '  if (dfloat(i4*i2) /= 8.0d0) stop 11'//new_line('a')// &
            '  x = float(i4)'//new_line('a')// &
            '  d = dfloat(i2)'//new_line('a')// &
            '  if (x /= 4.0 .or. d /= 2.0d0) stop 12'//new_line('a')// &
            '  stop 0'//new_line('a')// &
            'end program main'

        test_legacy_integer_conversions = expect_exit_status( &
            source, 0, scratch_path('ffc_probe_legacy_integer_conversions'))
    end function test_legacy_integer_conversions

    logical function test_legacy_real_conversions()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  real(8) :: d = 2.75d0'//new_line('a')// &
            '  real :: r = 3.5'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  integer :: k'//new_line('a')// &
            '  x = sngl(d)'//new_line('a')// &
            '  if (x /= 2.75) stop 1'//new_line('a')// &
            '  if (kind(sngl(d)) /= kind(1.0)) stop 2'//new_line('a')// &
            '  if (sngl(1d0) /= 1.0) stop 3'//new_line('a')// &
            '  k = ifix(r)'//new_line('a')// &
            '  if (k /= 3) stop 4'//new_line('a')// &
            '  if (idint(d) /= 2) stop 5'//new_line('a')// &
            '  if (idint(-d) /= -2) stop 6'//new_line('a')// &
            '  if (ifix(-r) /= -3) stop 7'//new_line('a')// &
            '  if (kind(idint(d)) /= kind(1)) stop 8'//new_line('a')// &
            '  if (kind(ifix(r)) /= kind(1)) stop 9'//new_line('a')// &
            '  stop 0'//new_line('a')// &
            'end program main'

        test_legacy_real_conversions = expect_exit_status( &
            source, 0, scratch_path('ffc_probe_legacy_real_conversions'))
    end function test_legacy_real_conversions

    logical function test_legacy_conversion_arity()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: i'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  x = float(i, 4)'//new_line('a')// &
            'end program main'

        test_legacy_conversion_arity = expect_error_contains( &
            source, 'invalid argument count', &
            scratch_path('ffc_probe_legacy_conversion_arity'))
    end function test_legacy_conversion_arity

    logical function test_legacy_real_conversion_checks()
        test_legacy_real_conversion_checks = expect_error_contains( &
            'program main'//new_line('a')// &
            '  real :: r = 3.5'//new_line('a')// &
            '  print *, ifix(r, 4)'//new_line('a')// &
            'end program main', 'invalid argument count', &
            scratch_path('ffc_probe_legacy_ifix_arity'))
        if (.not. expect_error_contains( &
            'program main'//new_line('a')// &
            '  print *, idint(2.5)'//new_line('a')// &
            'end program main', 'idint argument has the wrong type', &
            scratch_path('ffc_probe_legacy_idint_type'))) &
            test_legacy_real_conversion_checks = .false.
        if (.not. expect_error_contains( &
            'program main'//new_line('a')// &
            '  print *, sngl(2)'//new_line('a')// &
            'end program main', 'sngl argument must be REAL', &
            scratch_path('ffc_probe_legacy_sngl_type'))) &
            test_legacy_real_conversion_checks = .false.
    end function test_legacy_real_conversion_checks

    logical function test_legacy_conversion_type()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  x = dfloat(1.5)'//new_line('a')// &
            'end program main'

        test_legacy_conversion_type = expect_error_contains( &
            source, 'argument must be INTEGER', &
            scratch_path('ffc_probe_legacy_conversion_type'))
    end function test_legacy_conversion_type

    logical function test_legacy_conversion_kind_type()
        character(len=*), parameter :: float_source = &
            'program main'//new_line('a')// &
            '  integer :: k'//new_line('a')// &
            '  k = kind(float(1.5))'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: dfloat_source = &
            'program main'//new_line('a')// &
            '  integer :: k'//new_line('a')// &
            '  k = kind(dfloat(1.5))'//new_line('a')// &
            'end program main'

        test_legacy_conversion_kind_type = expect_error_contains( &
            float_source, 'argument must be INTEGER', &
            scratch_path('ffc_probe_legacy_kind_float_type'))
        if (.not. test_legacy_conversion_kind_type) return
        test_legacy_conversion_kind_type = expect_error_contains( &
            dfloat_source, 'argument must be INTEGER', &
            scratch_path('ffc_probe_legacy_kind_dfloat_type'))
    end function test_legacy_conversion_kind_type

    logical function test_legacy_conversion_shadowing()
        character(len=*), parameter :: f32_float = &
            'program main'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  x = float(3)'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            'contains'//new_line('a')// &
            '  real function float(i)'//new_line('a')// &
            '    integer :: i'//new_line('a')// &
            '    float = 7.0'//new_line('a')// &
            '  end function float'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: f64_float = &
            'program main'//new_line('a')// &
            '  real(8) :: x'//new_line('a')// &
            '  x = float(3)'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            'contains'//new_line('a')// &
            '  real(8) function float(i)'//new_line('a')// &
            '    integer :: i'//new_line('a')// &
            '    float = 8.0d0'//new_line('a')// &
            '  end function float'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: f32_dfloat = &
            'program main'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  x = dfloat(3)'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            'contains'//new_line('a')// &
            '  real function dfloat(i)'//new_line('a')// &
            '    integer :: i'//new_line('a')// &
            '    dfloat = 9.0'//new_line('a')// &
            '  end function dfloat'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: f64_dfloat = &
            'program main'//new_line('a')// &
            '  real(8) :: x'//new_line('a')// &
            '  x = dfloat(3)'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            'contains'//new_line('a')// &
            '  real(8) function dfloat(i)'//new_line('a')// &
            '    integer :: i'//new_line('a')// &
            '    dfloat = 10.0d0'//new_line('a')// &
            '  end function dfloat'//new_line('a')// &
            'end program main'

        test_legacy_conversion_shadowing = expect_output( &
            f32_float, '   7.00000000    '//new_line('a'), &
            scratch_path('ffc_probe_legacy_shadow_f32_float'))
        if (.not. test_legacy_conversion_shadowing) return
        test_legacy_conversion_shadowing = expect_output( &
            f64_float, '   8.0000000000000000     '//new_line('a'), &
            scratch_path('ffc_probe_legacy_shadow_f64_float'))
        if (.not. test_legacy_conversion_shadowing) return
        test_legacy_conversion_shadowing = expect_output( &
            f32_dfloat, '   9.00000000    '//new_line('a'), &
            scratch_path('ffc_probe_legacy_shadow_f32_dfloat'))
        if (.not. test_legacy_conversion_shadowing) return
        test_legacy_conversion_shadowing = expect_output( &
            f64_dfloat, '   10.000000000000000     '//new_line('a'), &
            scratch_path('ffc_probe_legacy_shadow_f64_dfloat'))
    end function test_legacy_conversion_shadowing

    logical function test_real_kind8_of_complex4()
        !! REAL(z, KIND=8) on a complex(4) widens the extracted component.
        test_real_kind8_of_complex4 = expect_output( &
            'program main'//new_line('a')// &
            '  complex :: z'//new_line('a')// &
            '  real(8) :: r'//new_line('a')// &
            '  z = (3.5, 4.0)'//new_line('a')// &
            '  r = real(z, kind=8)'//new_line('a')// &
            '  print *, r'//new_line('a')// &
            'end program main', &
            '   3.5000000000000000     '//new_line('a'), &
            scratch_path('ffc_probe_real_k8'))
    end function test_real_kind8_of_complex4

    logical function test_real_kind4_of_complex8()
        !! REAL(z, KIND=4) narrows the extracted component.
        test_real_kind4_of_complex8 = expect_output( &
            'program main'//new_line('a')// &
            '  complex(8) :: z'//new_line('a')// &
            '  real :: r'//new_line('a')// &
            '  z = (3.5d0, 4.0d0)'//new_line('a')// &
            '  r = real(z, kind=4)'//new_line('a')// &
            '  print *, r'//new_line('a')// &
            'end program main', &
            '   3.50000000    '//new_line('a'), &
            scratch_path('ffc_probe_real_k4'))
    end function test_real_kind4_of_complex8

    logical function test_real_no_kind_keeps_component_width()
        !! Without KIND, REAL(z) retains the complex component width.
        test_real_no_kind_keeps_component_width = expect_output( &
            'program main'//new_line('a')// &
            '  complex(8) :: z'//new_line('a')// &
            '  real(8) :: r'//new_line('a')// &
            '  z = (3.5d0, 4.0d0)'//new_line('a')// &
            '  r = real(z)'//new_line('a')// &
            '  print *, r'//new_line('a')// &
            'end program main', &
            '   3.5000000000000000     '//new_line('a'), &
            scratch_path('ffc_probe_real_default'))
    end function test_real_no_kind_keeps_component_width

    logical function test_aimag_keeps_component_width()
        !! AIMAG has no KIND selector and keeps the component width.
        test_aimag_keeps_component_width = expect_output( &
            'program main'//new_line('a')// &
            '  complex :: z'//new_line('a')// &
            '  real :: r'//new_line('a')// &
            '  z = (3.5, 4.25)'//new_line('a')// &
            '  r = aimag(z)'//new_line('a')// &
            '  print *, r'//new_line('a')// &
            'end program main', &
            '   4.25000000    '//new_line('a'), &
            scratch_path('ffc_probe_aimag'))
    end function test_aimag_keeps_component_width

end subroutine case_test_session_intrinsic_dispatch_compiler
