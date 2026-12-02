! fo: dispatcher
module ffc_case_test_session_image_control_compiler
    implicit none
    private
    public :: case_test_session_image_control_compiler
    interface
        subroutine case_test_session_image_control_compiler()
        end subroutine case_test_session_image_control_compiler
    end interface
end module ffc_case_test_session_image_control_compiler

subroutine case_test_session_image_control_compiler()
    ! SYNC ALL, SYNC IMAGES and SYNC MEMORY on the single image: execution
    ! continues past each statement, STAT= becomes 0 and ERRMSG= keeps its
    ! value (Fortran 2023 11.7.11). Expected output from gfortran
    ! -fcoarray=single.
    use ffc_test_support, only: scratch_path, expect_output, expect_error_contains
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    logical :: all_passed

    print *, '=== direct session image control compiler test ==='
    all_passed = .true.

    if (.not. expect_output( &
        'program main'//nl// &
        '  implicit none'//nl// &
        '  integer :: s, i'//nl// &
        '  character(len=30) :: m'//nl// &
        '  m = ''untouched'''//nl// &
        '  s = 99'//nl// &
        '  sync all'//nl// &
        '  sync all (stat=s, errmsg=m)'//nl// &
        '  print *, s, trim(m)'//nl// &
        '  s = 7'//nl// &
        '  sync images (*, stat=s)'//nl// &
        '  print *, s'//nl// &
        '  s = 7'//nl// &
        '  sync images ([1], stat=s)'//nl// &
        '  print *, s'//nl// &
        '  do i = 1, 2'//nl// &
        '    s = 7'//nl// &
        '    sync memory (stat=s)'//nl// &
        '    if (i == 1) then'//nl// &
        '      sync images (i)'//nl// &
        '    end if'//nl// &
        '  end do'//nl// &
        '  print *, s'//nl// &
        'end program main', &
        '           0 untouched'//nl// &
        '           0'//nl// &
        '           0'//nl// &
        '           0'//nl, &
        scratch_path('ffc_session_image_control_sync'))) all_passed = .false.

    if (.not. expect_error_contains( &
        'program main'//nl// &
        '  sync images (1.5)'//nl// &
        'end program main', 'image set must be an integer', &
        scratch_path('ffc_session_image_control_real_set'))) all_passed = .false.

    if (.not. expect_error_contains( &
        'program main'//nl// &
        '  real :: r'//nl// &
        '  sync all (stat=r)'//nl// &
        'end program main', 'STAT= variable must be a scalar default integer', &
        scratch_path('ffc_session_image_control_real_stat'))) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: single-image SYNC statements lower through direct LIRIC session'
end subroutine case_test_session_image_control_compiler
