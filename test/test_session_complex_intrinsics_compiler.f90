! fo: dispatcher
module ffc_case_test_session_complex_intrinsics_compiler
    implicit none
    private
    public :: case_test_session_complex_intrinsics_compiler
    interface
        subroutine case_test_session_complex_intrinsics_compiler()
        end subroutine case_test_session_complex_intrinsics_compiler
    end interface
end module ffc_case_test_session_complex_intrinsics_compiler

subroutine case_test_session_complex_intrinsics_compiler()
    use ffc_test_support, only: scratch_path
    ! Verify scalar complex intrinsics lower through the direct LIRIC session and
    ! print byte-for-byte like gfortran: conjg/dconjg, abs(complex) -> real
    ! magnitude, cmplx/dcmplx with a kind selector (keyword or positional), the
    ! single-argument cmplx (zero imaginary part), real(z, kind) extraction, and
    ! complex(dp) kind resolution.
    use session_program_lowering, only: lower_program_to_liric_exe
    use fortfront_compiler, only: compiler_frontend_options_t, &
        compiler_frontend_result_t, &
        compile_frontend_from_string, &
        INPUT_MODE_STANDARD
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session complex intrinsics compiler test ==='

    all_passed = .true.

    ! conjg(a) = (3, -4)
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex :: a, r'//new_line('a')// &
        '  a = (3.0, 4.0)'//new_line('a')// &
        '  r = conjg(a)'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        'conjg4')) all_passed = .false.

    ! abs((3,4)) = 5.0, complex(4) magnitude assigned to real
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex :: a'//new_line('a')// &
        '  real :: r'//new_line('a')// &
        '  a = (3.0, 4.0)'//new_line('a')// &
        '  r = abs(a)'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        'abs4')) all_passed = .false.

    ! abs((3,4)) = 5.0d0, complex(8) magnitude assigned to real(8)
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex(8) :: a'//new_line('a')// &
        '  real(8) :: r'//new_line('a')// &
        '  a = (3.0d0, 4.0d0)'//new_line('a')// &
        '  r = abs(a)'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        'abs8')) all_passed = .false.

    ! IEEE_VALUE NaNs survive complex ABS, and IEEE_IS_NAN observes both kinds.
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  use, intrinsic :: ieee_arithmetic, only: ieee_value, '// &
        'ieee_quiet_nan, ieee_is_nan'//new_line('a')// &
        '  complex :: a'//new_line('a')// &
        '  complex(8) :: b'//new_line('a')// &
        '  real :: r'//new_line('a')// &
        '  real(8) :: s'//new_line('a')// &
        '  a = cmplx(ieee_value(1.0, ieee_quiet_nan), 0.0)'//new_line('a')// &
        '  r = abs(a)'//new_line('a')// &
        '  if (.not. ieee_is_nan(r)) error stop 1'//new_line('a')// &
        '  b = cmplx(0.0d0, ieee_value(1.0d0, ieee_quiet_nan), 8)'// &
        new_line('a')// &
        '  s = abs(b)'//new_line('a')// &
        '  if (.not. ieee_is_nan(s)) error stop 2'//new_line('a')// &
        '  print *, "all tests passed"'//new_line('a')// &
        'end program main', &
        'abs_ieee_nan')) all_passed = .false.

    ! cmplx with keyword kind selector on two real arguments
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex(8) :: r'//new_line('a')// &
        '  r = cmplx(5.0d0, 6.0d0, kind=8)'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        'cmplx_kw_kind')) all_passed = .false.

    ! cmplx with positional kind selector
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex(8) :: r'//new_line('a')// &
        '  r = cmplx(1.0d0, 2.0d0, 8)'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        'cmplx_pos_kind')) all_passed = .false.

    ! single-argument cmplx gives a zero imaginary part
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex :: r'//new_line('a')// &
        '  r = cmplx(7.0)'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        'cmplx_single')) all_passed = .false.

    ! dcmplx and dconjg on real(8) arguments
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex(8) :: r'//new_line('a')// &
        '  r = dconjg(dcmplx(1.5d0, 2.5d0))'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        'end program main', &
        'dcmplx_dconjg')) all_passed = .false.

    ! complex(dp) kind resolution plus real(z, dp) extraction
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  use, intrinsic :: iso_fortran_env, only: dp => real64'//new_line('a')// &
        '  complex(dp) :: z'//new_line('a')// &
        '  z = dcmplx(1.5d0, 2.5d0)'//new_line('a')// &
        '  print *, real(z, dp), aimag(z)'//new_line('a')// &
        'end program main', &
        'complex_dp_extract')) all_passed = .false.

    ! Printed complex expressions keep the kind of 10.1.9.3: complex(4)
    ! with integer stays complex(4), with real(8) it becomes complex(8).
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex :: z'//new_line('a')// &
        '  real(8) :: d'//new_line('a')// &
        '  z = (3.0, 4.0)'//new_line('a')// &
        '  d = 0.5d0'//new_line('a')// &
        '  print *, z*2'//new_line('a')// &
        '  print *, abs(z)'//new_line('a')// &
        '  print *, -z, conjg(z)*2'//new_line('a')// &
        '  print *, z*d'//new_line('a')// &
        'end program main', &
        'complex_print_kind')) all_passed = .false.

    ! Elemental complex intrinsics follow the C99 functions gfortran calls.
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex :: z'//new_line('a')// &
        '  z = (0.5, -1.25)'//new_line('a')// &
        '  print *, sin(z)'//new_line('a')// &
        '  print *, cos(z)'//new_line('a')// &
        '  print *, tan(z)'//new_line('a')// &
        '  print *, exp(z)'//new_line('a')// &
        '  print *, log(z)'//new_line('a')// &
        '  print *, sqrt(z)'//new_line('a')// &
        '  print *, sinh(z)'//new_line('a')// &
        '  print *, cosh(z)'//new_line('a')// &
        '  print *, tanh(z)'//new_line('a')// &
        '  print *, asin(z)'//new_line('a')// &
        '  print *, acos(z)'//new_line('a')// &
        '  print *, atan(z)'//new_line('a')// &
        '  print *, asinh(z)'//new_line('a')// &
        '  print *, acosh(z)'//new_line('a')// &
        '  print *, atanh(z)'//new_line('a')// &
        'end program main', &
        'complex_math4')) all_passed = .false.

    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  complex(8) :: z'//new_line('a')// &
        '  z = (-0.75d0, 2.0d0)'//new_line('a')// &
        '  print *, sin(z)'//new_line('a')// &
        '  print *, cos(z)'//new_line('a')// &
        '  print *, tan(z)'//new_line('a')// &
        '  print *, exp(z)'//new_line('a')// &
        '  print *, log(z)'//new_line('a')// &
        '  print *, sqrt(z)'//new_line('a')// &
        '  print *, sinh(z)'//new_line('a')// &
        '  print *, cosh(z)'//new_line('a')// &
        '  print *, tanh(z)'//new_line('a')// &
        '  print *, asin(z)'//new_line('a')// &
        '  print *, acos(z)'//new_line('a')// &
        '  print *, atan(z)'//new_line('a')// &
        '  print *, asinh(z)'//new_line('a')// &
        '  print *, acosh(z)'//new_line('a')// &
        '  print *, atanh(z)'//new_line('a')// &
        'end program main', &
        'complex_math8')) all_passed = .false.

    ! Components and KIND of a complex intrinsic result keep the argument kind,
    ! also for a kind named through an iso_fortran_env rename.
    if (.not. matches_gfortran( &
        'program main'//new_line('a')// &
        '  use, intrinsic :: iso_fortran_env, only: wp => real64'//new_line('a')// &
        '  complex(wp) :: z'//new_line('a')// &
        '  real(wp) :: r'//new_line('a')// &
        '  z = (1.0_wp, 2.0_wp)'//new_line('a')// &
        '  r = real(sin(z), wp)'//new_line('a')// &
        '  print *, r, aimag(sin(z))'//new_line('a')// &
        '  print *, z*2, kind(sin(z)), kind(aimag(z*2))'//new_line('a')// &
        '  print *, conjg(exp(z))'//new_line('a')// &
        'end program main', &
        'complex_math_parts')) all_passed = .false.

    ! gfortran.dg/associate_79.f90 (#803).
    if (.not. matches_gfortran( &
        'program demo'//new_line('a')// &
        '  use, intrinsic :: iso_fortran_env, only: wp => real64'//new_line('a')// &
        '  implicit none'//new_line('a')// &
        '  complex(wp) :: z'//new_line('a')// &
        '  real(wp) :: re_ref, im_ref'//new_line('a')// &
        '  z = (1.0_wp, 2.0_wp)'//new_line('a')// &
        '  re_ref = real (sin (z), wp)'//new_line('a')// &
        '  im_ref = aimag (sin (z))'//new_line('a')// &
        '  associate (k => myfunc (z))'//new_line('a')// &
        '    if (kind (k%re) /= kind (1.0_wp)) stop 1'//new_line('a')// &
        '    if (kind (k%im) /= kind (1.0_wp)) stop 2'//new_line('a')// &
        '    if (kind (aimag (k)) /= kind (1.0_wp)) stop 3'//new_line('a')// &
        '    if (abs (k%re - re_ref) > 1.0e-12_wp) stop 4'//new_line('a')// &
        '    if (abs (k%im - im_ref) > 1.0e-12_wp) stop 5'//new_line('a')// &
        '    if (abs (aimag (k) - im_ref) > 1.0e-12_wp) stop 6'//new_line('a')// &
        '  end associate'//new_line('a')// &
        'contains'//new_line('a')// &
        '  complex(wp) function myfunc (x)'//new_line('a')// &
        '    complex(wp), intent(in) :: x'//new_line('a')// &
        '    myfunc = sin (x)'//new_line('a')// &
        '  end function myfunc'//new_line('a')// &
        'end program demo', &
        'associate_79')) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: scalar complex intrinsics match gfortran'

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
        base = scratch_path('ffc_cxi_')//trim(stem)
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

end subroutine case_test_session_complex_intrinsics_compiler
