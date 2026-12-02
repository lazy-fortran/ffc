! fo: dispatcher
module ffc_case_test_session_collectives_compiler
    implicit none
    private
    public :: case_test_session_collectives_compiler
    interface
        subroutine case_test_session_collectives_compiler()
        end subroutine case_test_session_collectives_compiler
    end interface
end module ffc_case_test_session_collectives_compiler

subroutine case_test_session_collectives_compiler()
    ! CO_SUM, CO_MIN, CO_MAX, CO_BROADCAST and CO_REDUCE on the single image
    ! leave A unchanged, set STAT= to 0 and leave ERRMSG= unchanged. Expected
    ! output from gfortran -fcoarray=single.
    use ffc_test_support, only: scratch_path, expect_output, expect_error_contains
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    logical :: all_passed

    print *, '=== direct session collectives compiler test ==='
    all_passed = .true.

    if (.not. expect_output( &
        'program main'//nl// &
        '  implicit none'//nl// &
        '  integer :: i, st, v(3)'//nl// &
        '  real :: r'//nl// &
        '  real(8) :: d(2,2)'//nl// &
        '  character(len=20) :: msg'//nl// &
        '  i = 4'//nl// &
        '  call co_sum(i)'//nl// &
        '  v = [1, 5, 3]'//nl// &
        '  call co_max(v)'//nl// &
        '  r = 2.5'//nl// &
        '  call co_min(r, result_image=1)'//nl// &
        '  call co_broadcast(i, source_image=1)'//nl// &
        '  print *, i, v, r'//nl// &
        '  st = -7'//nl// &
        '  msg = ''untouched'''//nl// &
        '  d = reshape([1d0, 2d0, 3d0, 4d0], [2, 2])'//nl// &
        '  call co_sum(d, stat=st, errmsg=msg)'//nl// &
        '  print *, st, trim(msg), d(2,1)'//nl// &
        '  st = -7'//nl// &
        '  call co_max(v, 1, st)'//nl// &
        '  print *, st'//nl// &
        '  st = -7'//nl// &
        '  call co_min(a=i, result_image=1, stat=st, errmsg=msg)'//nl// &
        '  print *, i, st'//nl// &
        '  call co_reduce(i, add, stat=st)'//nl// &
        '  print *, i, st'//nl// &
        'contains'//nl// &
        '  pure function add(a, b) result(c)'//nl// &
        '    integer, intent(in) :: a, b'//nl// &
        '    integer :: c'//nl// &
        '    c = a + b'//nl// &
        '  end function add'//nl// &
        'end program main', &
        '           4           1           5           3   2.50000000    '//nl// &
        '           0 untouched   2.0000000000000000     '//nl// &
        '           0'//nl// &
        '           4           0'//nl// &
        '           4           0'//nl, &
        scratch_path('ffc_session_collectives'))) all_passed = .false.

    if (.not. expect_error_contains( &
        'program main'//nl// &
        '  integer :: n'//nl// &
        '  n = 1'//nl// &
        '  call co_broadcast(n)'//nl// &
        'end program main', &
        'SOURCE_IMAGE is required', &
        scratch_path('ffc_session_collectives_no_source'))) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: single-image collectives lower through direct LIRIC session'
end subroutine case_test_session_collectives_compiler
