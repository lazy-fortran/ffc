! fo: dispatcher
module ffc_case_test_session_atomics_compiler
    implicit none
    private
    public :: case_test_session_atomics_compiler
    interface
        subroutine case_test_session_atomics_compiler()
        end subroutine case_test_session_atomics_compiler
    end interface
end module ffc_case_test_session_atomics_compiler

subroutine case_test_session_atomics_compiler()
    ! The atomic subroutines on the single image, with positional and keyword
    ! arguments, coindexed and array element atoms, STAT= and a logical atom.
    ! Expected output from gfortran -fcoarray=single.
    use ffc_test_support, only: expect_output, expect_error_contains, scratch_path
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    logical :: all_passed

    print *, '=== direct session atomics compiler test ==='
    all_passed = .true.

    if (.not. expect_output( &
        'program p'//nl// &
        '  use iso_fortran_env, only: atomic_int_kind, atomic_logical_kind'//nl// &
        '  implicit none'//nl// &
        '  integer(atomic_int_kind) :: c[*]'//nl// &
        '  integer(atomic_int_kind) :: arr(3)[*]'//nl// &
        '  logical(atomic_logical_kind) :: flag[*]'//nl// &
        '  integer :: old, st, v'//nl// &
        '  logical :: lv'//nl// &
        '  call atomic_define(c, 12)'//nl// &
        '  call atomic_and(c, 10, stat=st)'//nl// &
        '  call atomic_ref(v, c)'//nl// &
        '  print *, v, st'//nl// &
        '  call atomic_or(c[1], 5)'//nl// &
        '  call atomic_xor(c, 3)'//nl// &
        '  call atomic_ref(v, c[this_image()])'//nl// &
        '  print *, v'//nl// &
        '  call atomic_fetch_and(c, 6, old)'//nl// &
        '  call atomic_ref(v, c)'//nl// &
        '  print *, v, old'//nl// &
        '  call atomic_cas(c, old, 6, 42)'//nl// &
        '  call atomic_ref(v, c)'//nl// &
        '  print *, v, old'//nl// &
        '  call atomic_cas(c, old, 6, 99, st)'//nl// &
        '  call atomic_ref(v, c)'//nl// &
        '  print *, v, old, st'//nl// &
        '  arr = 0'//nl// &
        '  call atomic_add(arr(2)[1], 7)'//nl// &
        '  call atomic_fetch_or(atom=arr(3), value=9, old=old)'//nl// &
        '  print *, arr, old'//nl// &
        '  call atomic_define(flag, .true.)'//nl// &
        '  call atomic_ref(lv, flag)'//nl// &
        '  print *, lv'//nl// &
        'end program', &
        '           8           0'//nl// &
        '          14'//nl// &
        '           6          14'//nl// &
        '          42           6'//nl// &
        '          42          42           0'//nl// &
        '           0           7           9           0'//nl// &
        ' T'//nl, &
        scratch_path('ffc_session_atomics'))) all_passed = .false.

    if (.not. expect_error_contains( &
        'program main'//nl// &
        '  real :: a[*]'//nl// &
        '  call atomic_define(a, 1.0)'//nl// &
        'end program main', &
        'ATOM must be integer(atomic_int_kind)', &
        scratch_path('ffc_session_atomics_kind'))) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: single-image atomic subroutines lower through direct LIRIC session'
end subroutine case_test_session_atomics_compiler
