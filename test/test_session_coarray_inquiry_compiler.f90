! fo: dispatcher
module ffc_case_test_session_coarray_inquiry_compiler
    implicit none
    private
    public :: case_test_session_coarray_inquiry_compiler
    interface
        subroutine case_test_session_coarray_inquiry_compiler()
        end subroutine case_test_session_coarray_inquiry_compiler
    end interface
end module ffc_case_test_session_coarray_inquiry_compiler

subroutine case_test_session_coarray_inquiry_compiler()
    ! Coindexed references, LCOBOUND, UCOBOUND, COSHAPE, THIS_IMAGE(COARRAY)
    ! and IMAGE_INDEX of explicit-coshape coarrays on the single image.
    ! Expected output from gfortran -fcoarray=single.
    use ffc_test_support, only: expect_output, expect_error_contains, scratch_path
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    logical :: all_passed

    print *, '=== direct session coarray inquiry compiler test ==='
    all_passed = .true.

    if (.not. expect_output( &
        'program p'//nl// &
        '  implicit none'//nl// &
        '  integer, parameter :: n = 3'//nl// &
        '  integer :: x[*]'//nl// &
        '  real :: a(3)[2,0:*]'//nl// &
        '  integer :: c[-1:n, 4, 5:*]'//nl// &
        '  real :: r'//nl// &
        '  print *, lcobound(x), ucobound(x)'//nl// &
        '  print *, lcobound(a), ucobound(a), coshape(a)'//nl// &
        '  print *, lcobound(c), ucobound(c), coshape(c), this_image(c)'//nl// &
        '  print *, lcobound(c, 1), ucobound(c, dim=2), this_image(a, 2)'//nl// &
        '  print *, image_index(x, [1]), image_index(a, [1, 0]), image_index(a, [2, 0])'//nl// &
        '  print *, image_index(c, [-1, 1, 5]), image_index(c, [0, 1, 5])'//nl// &
        '  r = ucobound(c, 1) * 0.5'//nl// &
        '  print *, r'//nl// &
        'end program', &
        '           1           1'//nl// &
        '           1           0           2           0           2           1'//nl// &
        '          -1           1           5           3           4           5'// &
        '           5           4           1          -1           1           5'//nl// &
        '          -1           4           0'//nl// &
        '           1           1           0'//nl// &
        '           1           0'//nl// &
        '   1.50000000    '//nl, &
        scratch_path('ffc_session_coarray_inquiry'))) all_passed = .false.

    if (.not. expect_output( &
        'program p'//nl// &
        '  implicit none'//nl// &
        '  integer :: x[*]'//nl// &
        '  real :: a(3)[*]'//nl// &
        '  x = 5'//nl// &
        '  a = [1.0, 2.0, 3.0]'//nl// &
        '  x[1] = x + 1'//nl// &
        '  a(2)[this_image()] = 7.0'//nl// &
        '  print *, x, x[1], a'//nl// &
        '  print *, lcobound(x), ucobound(x)'//nl// &
        'end program', &
        '           6           6   1.00000000       7.00000000       3.00000000    '//nl// &
        '           1           1'//nl, &
        scratch_path('ffc_session_coarray_coindexed'))) all_passed = .false.

    ! STAT= of an image selector is 0 on the single image, also inside a
    ! condition and a loop body.
    if (.not. expect_output( &
        'program p'//nl// &
        '  implicit none'//nl// &
        '  integer :: x[*]'//nl// &
        '  integer :: s, t'//nl// &
        '  real :: a(3)[2,*]'//nl// &
        '  x = 5'//nl// &
        '  a = [1.0, 2.0, 3.0]'//nl// &
        '  x[1] = x + 1'//nl// &
        '  a(2)[1, 1] = 7.0'//nl// &
        '  s = -1'//nl// &
        '  t = -1'//nl// &
        '  print *, x, x[1], a, a(3)[1,1]'//nl// &
        '  x[1, stat=s] = x[this_image()] * 2'//nl// &
        '  print *, x, s'//nl// &
        '  a(:)[1,1] = 0.5'//nl// &
        '  if (x[1, stat=t] > 0) print *, a, t'//nl// &
        '  do s = 1, 2'//nl// &
        '    t = -s'//nl// &
        '    print *, x[1, stat=t] + s, t'//nl// &
        '  end do'//nl// &
        'end program', &
        '           6           6   1.00000000       7.00000000       3.00000000       3.00000000    '//nl// &
        '          12           0'//nl// &
        '  0.500000000      0.500000000      0.500000000               0'//nl// &
        '          13           0'//nl// &
        '          14           0'//nl, &
        scratch_path('ffc_session_coarray_selector_stat'))) all_passed = .false.

    if (.not. expect_error_contains( &
        'program main'//nl// &
        '  integer :: x'//nl// &
        '  print *, lcobound(x, 1)'//nl// &
        'end program main', &
        'x is not a coarray', &
        scratch_path('ffc_session_coarray_not_coarray'))) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: single-image coarray inquiries lower through direct LIRIC session'
end subroutine case_test_session_coarray_inquiry_compiler
