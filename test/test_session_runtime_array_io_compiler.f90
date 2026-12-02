! fo: dispatcher
module ffc_case_test_session_runtime_array_io_compiler
    implicit none
    private
    public :: case_test_session_runtime_array_io_compiler
    interface
        subroutine case_test_session_runtime_array_io_compiler()
        end subroutine case_test_session_runtime_array_io_compiler
    end interface
end module ffc_case_test_session_runtime_array_io_compiler

subroutine case_test_session_runtime_array_io_compiler()
    ! Arrays and implied-dos in runtime-interpreted transfers: whole fixed,
    ! allocatable and character arrays, constant sections of any stride,
    ! and implied-dos with constant bounds, in formatted and list-directed
    ! WRITE and READ. Expected output matches gfortran byte for byte.
    use ffc_test_support, only: scratch_path, expect_output
    implicit none
    save

    logical :: all_passed

    print *, '=== runtime array transfer compiler test ==='

    all_passed = .true.
    if (.not. test_whole_arrays()) all_passed = .false.
    if (.not. test_sections()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: array items lower through the runtime transfer'

contains

    logical function test_whole_arrays()
        character(len=:), allocatable :: source

        source = &
            'program main'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  real :: v(3), m(2,2)'//new_line('a')// &
            '  integer :: k(2), i, n, b(4)'//new_line('a')// &
            '  integer, allocatable :: al(:)'//new_line('a')// &
            '  character(len=3) :: cs(3)'//new_line('a')// &
            '  logical :: lg(2)'//new_line('a')// &
            '  character(len=20) :: buf'//new_line('a')// &
            '  v = [1.5, 2.5, 3.5]'//new_line('a')// &
            '  m = reshape([1.0, 2.0, 3.0, 4.0], [2, 2])'//new_line('a')// &
            '  k = [7, 8]'//new_line('a')// &
            '  cs = [''ab '', ''cde'', ''f  '']'//new_line('a')// &
            '  lg = [.true., .false.]'//new_line('a')// &
            '  allocate(al(3))'//new_line('a')// &
            '  al = [4, 5, 6]'//new_line('a')// &
            '  print ''(a,3f6.2)'', ''x'', v'//new_line('a')// &
            '  print ''(4f5.1)'', m'//new_line('a')// &
            '  print ''(3i2,1x,3(a,"|"),2l2)'', al, cs, lg'//new_line('a')// &
            '  print ''(*(i0,:,","))'', (k(i), i=2,1,-1), (i*i, i=1,3)'//new_line('a')// &
            '  open(newunit=n, file='''//scratch_path('ffc_runtime_array_io.dat')//''', &'// &
            new_line('a')//'       status=''replace'')'//new_line('a')// &
            '  write(n, *) k, v'//new_line('a')// &
            '  write(n, ''(4i3)'') (i, i=1,4)'//new_line('a')// &
            '  rewind(n)'//new_line('a')// &
            '  read(n, *) b(1:2)'//new_line('a')// &
            '  read(n, ''(4i3)'') (b(i), i=4,1,-1)'//new_line('a')// &
            '  print *, b'//new_line('a')// &
            '  close(n, status=''delete'')'//new_line('a')// &
            '  buf = ''10 20 30'''//new_line('a')// &
            '  read(buf, *) al'//new_line('a')// &
            '  print *, al'//new_line('a')// &
            'end program main'

        test_whole_arrays = expect_output(source, &
            'x  1.50  2.50  3.50'//new_line('a')// &
            '  1.0  2.0  3.0  4.0'//new_line('a')// &
            ' 4 5 6 ab |cde|f  | T F'//new_line('a')// &
            '8,7,1,4,9'//new_line('a')// &
            '           4           3           2           1'//new_line('a')// &
            '          10          20          30'//new_line('a'), &
            scratch_path('ffc_runtime_array_io_whole_test'))
    end function test_whole_arrays

    logical function test_sections()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: a(3,4), i, j'//new_line('a')// &
            '  real :: r(6)'//new_line('a')// &
            '  character(len=4) :: c(4)'//new_line('a')// &
            '  integer, allocatable :: al(:,:)'//new_line('a')// &
            '  do j = 1, 4'//new_line('a')// &
            '    do i = 1, 3'//new_line('a')// &
            '      a(i,j) = 10*i + j'//new_line('a')// &
            '    end do'//new_line('a')// &
            '  end do'//new_line('a')// &
            '  r = [(real(i)/2, i=1,6)]'//new_line('a')// &
            '  c = [''ab  '', ''cd  '', ''ef  '', ''gh  '']'//new_line('a')// &
            '  print ''(4i4)'', a(2,:)'//new_line('a')// &
            '  print ''(3i4)'', a(:,3)'//new_line('a')// &
            '  print ''(*(i3))'', a(1:3:2, 2:4:2)'//new_line('a')// &
            '  print ''(3f5.1)'', r(6:1:-2)'//new_line('a')// &
            '  print ''(2a)'', c(2:3)'//new_line('a')// &
            '  allocate(al(2,2))'//new_line('a')// &
            '  al = 7'//new_line('a')// &
            '  al(2,1) = 3'//new_line('a')// &
            '  print ''(4i2)'', al'//new_line('a')// &
            '  write(*, ''(2i3)'') ((a(i,j), j=1,2), i=1,2)'//new_line('a')// &
            'end program'

        test_sections = expect_output(source, &
            '  21  22  23  24'//new_line('a')// &
            '  13  23  33'//new_line('a')// &
            ' 12 32 14 34'//new_line('a')// &
            '  3.0  2.0  1.0'//new_line('a')// &
            'cd  ef  '//new_line('a')// &
            ' 7 3 7 7'//new_line('a')// &
            ' 11 12'//new_line('a')// &
            ' 21 22'//new_line('a'), &
            scratch_path('ffc_runtime_array_io_section_test'))
    end function test_sections

end subroutine case_test_session_runtime_array_io_compiler
