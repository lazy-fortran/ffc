! fo: dispatcher
module ffc_case_test_session_image_inquiry_compiler
    implicit none
    private
    public :: case_test_session_image_inquiry_compiler
    interface
        subroutine case_test_session_image_inquiry_compiler()
        end subroutine case_test_session_image_inquiry_compiler
    end interface
end module ffc_case_test_session_image_inquiry_compiler

subroutine case_test_session_image_inquiry_compiler()
    ! THIS_IMAGE() and NUM_IMAGES() of the single image are 1 in integer,
    ! real, array, format, condition and argument contexts. Expected output
    ! from gfortran -fcoarray=single.
    use ffc_test_support, only: scratch_path, expect_output
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    logical :: all_passed

    print *, '=== direct session image inquiry compiler test ==='
    all_passed = .true.

    if (.not. expect_output( &
        'program main'//nl// &
        '  implicit none'//nl// &
        '  integer :: me, n, a(4)'//nl// &
        '  real :: r'//nl// &
        '  me = this_image()'//nl// &
        '  n = num_images()'//nl// &
        '  if (this_image() == 1) print *, ''root'', me, n'//nl// &
        '  r = this_image() * 2.5'//nl// &
        '  print *, r'//nl// &
        '  a = this_image()'//nl// &
        '  print *, a, num_images() + 1, mod(this_image(), 2)'//nl// &
        '  print ''(a,i0,a,i0)'', ''image '', this_image(), '' of '', num_images()'//nl// &
        '  call show(this_image())'//nl// &
        'contains'//nl// &
        '  subroutine show(k)'//nl// &
        '    integer, intent(in) :: k'//nl// &
        '    print *, ''k='', k'//nl// &
        '  end subroutine show'//nl// &
        'end program main', &
        ' root           1           1'//nl// &
        '   2.50000000    '//nl// &
        '           1           1           1           1           2           1'//nl// &
        'image 1 of 1'//nl// &
        ' k=           1'//nl, &
        scratch_path('ffc_session_image_inquiry'))) all_passed = .false.

    ! The coercion of an intrinsic integer result in a REAL expression is
    ! shared with SIZE.
    if (.not. expect_output( &
        'program main'//nl// &
        '  integer :: a(3)'//nl// &
        '  real :: r'//nl// &
        '  r = size(a) * 2.5'//nl// &
        '  print *, r'//nl// &
        'end program main', &
        '   7.50000000    '//nl, &
        scratch_path('ffc_session_image_inquiry_size'))) all_passed = .false.

    ! Image 1 is running, and no image has failed or stopped.
    if (.not. expect_output( &
        'program main'//nl// &
        '  implicit none'//nl// &
        '  integer :: k'//nl// &
        '  k = 1'//nl// &
        '  print *, image_status(k), image_status(1) + 5'//nl// &
        '  print *, ''lists:'', failed_images(), stopped_images(), ''|'''//nl// &
        '  if (image_status(this_image()) == 0) print *, ''running'''//nl// &
        'end program main', &
        '           0           5'//nl// &
        ' lists:|'//nl// &
        ' running'//nl, &
        scratch_path('ffc_session_image_status'))) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: single-image THIS_IMAGE and NUM_IMAGES lower through direct LIRIC session'
end subroutine case_test_session_image_inquiry_compiler
