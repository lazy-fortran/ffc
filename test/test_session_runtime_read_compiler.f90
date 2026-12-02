! fo: dispatcher
module ffc_case_test_session_runtime_read_compiler
    implicit none
    private
    public :: case_test_session_runtime_read_compiler
    interface
        subroutine case_test_session_runtime_read_compiler()
        end subroutine case_test_session_runtime_read_compiler
    end interface
end module ffc_case_test_session_runtime_read_compiler

subroutine case_test_session_runtime_read_compiler()
    ! READ interpreted at run time: list-directed null values, repeat counts,
    ! slash termination and quoted strings, formatted BZ, implied decimal
    ! point, A width, T positioning and Z editing, and a file read loop with
    ! IOSTAT= and END= after list-directed WRITEs. Expected output matches
    ! gfortran byte for byte.
    use ffc_test_support, only: scratch_path, expect_output
    implicit none
    save

    logical :: all_passed

    print *, '=== runtime-interpreted read compiler test ==='

    all_passed = .true.
    if (.not. test_internal_read()) all_passed = .false.
    if (.not. test_file_read()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: runtime-interpreted reads lower through direct LIRIC session'

contains

    logical function test_internal_read()
        character(len=:), allocatable :: source

        source = &
            'program main'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: i, j, k'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  logical :: l'//new_line('a')// &
            '  character(len=6) :: s, t'//new_line('a')// &
            '  character(len=40) :: b'//new_line('a')// &
            '  i = -1'//new_line('a')// &
            '  j = -2'//new_line('a')// &
            '  k = -3'//new_line('a')// &
            '  b = ''1, , 3'''//new_line('a')// &
            '  read(b, *) i, j, k'//new_line('a')// &
            '  print *, i, j, k'//new_line('a')// &
            '  b = ''2*7 8'''//new_line('a')// &
            '  read(b, *) i, j, k'//new_line('a')// &
            '  print *, i, j, k'//new_line('a')// &
            '  b = ''4 / 9'''//new_line('a')// &
            '  read(b, *) i, j'//new_line('a')// &
            '  print *, i, j'//new_line('a')// &
            '  b = '' .true. ''''ab''''''''c'''' xyz,'''//new_line('a')// &
            '  read(b, *) l, s, t'//new_line('a')// &
            '  print *, l, ''['', s, '']'', ''['', t, '']'''//new_line('a')// &
            '  b = ''1 2  12345'''//new_line('a')// &
            '  read(b, ''(bz,i2,i2,f6.2)'') i, j, x'//new_line('a')// &
            '  print *, i, j, x'//new_line('a')// &
            '  b = ''abcdefgh ff'''//new_line('a')// &
            '  read(b, ''(a3,1x,a,t10,z2)'') s, t, k'//new_line('a')// &
            '  print *, ''['', s, '']'', ''['', t, '']'', k'//new_line('a')// &
            'end program main'

        test_internal_read = expect_output(source, &
            '           1          -2           3'//new_line('a')// &
            '           7           7           8'//new_line('a')// &
            '           4           7'//new_line('a')// &
            ' T [ab''c  ][xyz   ]'//new_line('a')// &
            '          10          20   123.449997    '//new_line('a')// &
            ' [abc   ][efgh f]         255'//new_line('a'), &
            scratch_path('ffc_runtime_read_internal_test'))
    end function test_internal_read

    logical function test_file_read()
        character(len=:), allocatable :: source

        source = &
            'program main'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: u, n, i, ios'//new_line('a')// &
            '  real :: v'//new_line('a')// &
            '  character(len=8) :: name'//new_line('a')// &
            '  open(newunit=u, file='''//scratch_path('ffc_runtime_read_file.dat')//''', &'// &
            new_line('a')//'       status=''replace'')'//new_line('a')// &
            '  write(u, *) 2, ''rows'''//new_line('a')// &
            '  write(u, *) ''alpha'', 1.5'//new_line('a')// &
            '  write(u, *) ''beta'', -0.25'//new_line('a')// &
            '  close(u)'//new_line('a')// &
            '  open(newunit=u, file='''//scratch_path('ffc_runtime_read_file.dat')//''', &'// &
            new_line('a')//'       status=''old'')'//new_line('a')// &
            '  read(u, *) n'//new_line('a')// &
            '  do i = 1, n'//new_line('a')// &
            '    read(u, *) name, v'//new_line('a')// &
            '    print ''(a,f6.2)'', name, v'//new_line('a')// &
            '  end do'//new_line('a')// &
            '  read(u, *, iostat=ios) name'//new_line('a')// &
            '  print *, ios'//new_line('a')// &
            '  rewind(u)'//new_line('a')// &
            '  n = 0'//new_line('a')// &
            '  do'//new_line('a')// &
            '    read(u, ''(a)'', end=10) name'//new_line('a')// &
            '    n = n + 1'//new_line('a')// &
            '  end do'//new_line('a')// &
            '10 print *, n'//new_line('a')// &
            '  close(u, status=''delete'')'//new_line('a')// &
            'end program main'

        test_file_read = expect_output(source, &
            'alpha     1.50'//new_line('a')// &
            'beta     -0.25'//new_line('a')// &
            '          -1'//new_line('a')// &
            '           3'//new_line('a'), &
            scratch_path('ffc_runtime_read_file_test'))
    end function test_file_read

end subroutine case_test_session_runtime_read_compiler
