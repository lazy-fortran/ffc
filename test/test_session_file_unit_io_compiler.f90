! fo: dispatcher
module ffc_case_test_session_file_unit_io_compiler
    implicit none
    private
    public :: case_test_session_file_unit_io_compiler
    interface
        subroutine case_test_session_file_unit_io_compiler()
        end subroutine case_test_session_file_unit_io_compiler
    end interface
end module ffc_case_test_session_file_unit_io_compiler

subroutine case_test_session_file_unit_io_compiler()
    use ffc_test_support, only: scratch_path, expect_output, &
        expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session file-unit I/O compiler test ==='

    all_passed = .true.
    if (.not. test_newunit_roundtrip()) all_passed = .false.
    if (.not. test_variable_unit_literal_write()) all_passed = .false.
    if (.not. test_implicit_unit_connection()) all_passed = .false.
    if (.not. test_unformatted_gfortran_layout()) all_passed = .false.
    if (.not. test_unformatted_logical_kinds()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: file-unit write/rewind/read round-trips match gfortran'

contains

    ! OPEN(newunit=) then write two records, rewind, read them back. Exercises
    ! list-directed file write and read for integer and real scalars.
    logical function test_newunit_roundtrip()
        character(len=:), allocatable :: source

        source = &
            'program main'//new_line('a')// &
            '  integer :: u, n'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  open(newunit=u, file='''//scratch_path('ffc_fui_a.dat')//''', status=''replace'')'// &
            new_line('a')// &
            '  write(u, *) 7'//new_line('a')// &
            '  write(u, *) 2.5'//new_line('a')// &
            '  rewind(u)'//new_line('a')// &
            '  read(u, *) n'//new_line('a')// &
            '  read(u, *) x'//new_line('a')// &
            '  close(u)'//new_line('a')// &
            '  print *, n'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            'end program main'

        test_newunit_roundtrip = expect_output( &
            source, &
            '           7'//new_line('a')// &
            '   2.50000000    '//new_line('a'), &
            scratch_path('ffc_session_file_unit_newunit'))
    end function test_newunit_roundtrip

    ! OPEN by a variable unit number, WRITE by the literal number, rewind, read
    ! back by the variable. The literal and the variable must resolve to the
    ! same connection.
    logical function test_variable_unit_literal_write()
        character(len=:), allocatable :: source

        source = &
            'program main'//new_line('a')// &
            '  integer :: u, n'//new_line('a')// &
            '  u = 17'//new_line('a')// &
            '  open(unit=u, file='''//scratch_path('ffc_fui_b.dat')//''', status=''unknown'')'// &
            new_line('a')// &
            '  write(17, ''(I0)'') 42'//new_line('a')// &
            '  rewind(u)'//new_line('a')// &
            '  read(u, *) n'//new_line('a')// &
            '  close(u)'//new_line('a')// &
            '  print *, n'//new_line('a')// &
            'end program main'

        test_variable_unit_literal_write = expect_output( &
            source, '          42'//new_line('a'), &
            scratch_path('ffc_session_file_unit_varlit'))
    end function test_variable_unit_literal_write

    ! A numeric unit used without OPEN is implicitly preconnected to fort.<N>.
    logical function test_implicit_unit_connection()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: n'//new_line('a')// &
            '  write(21, *) 99'//new_line('a')// &
            '  rewind(21)'//new_line('a')// &
            '  read(21, *) n'//new_line('a')// &
            '  print *, n'//new_line('a')// &
            'end program main'

        test_implicit_unit_connection = expect_output( &
            source, '          99'//new_line('a'), &
            scratch_path('ffc_session_file_unit_implicit'))
    end function test_implicit_unit_connection

    ! Unformatted sequential records carry gfortran's 4-byte length markers
    ! and stream files carry none. The program dumps both files byte by byte
    ! through stream input, so equal output means byte-identical files, and
    ! it reads each file back with the same compiler.
    logical function test_unformatted_gfortran_layout()
        character(len=:), allocatable :: source, seq, str

        seq = scratch_path('ffc_fui_uf_seq.bin')
        str = scratch_path('ffc_fui_uf_str.bin')
        source = &
            'program ut'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: i, j, a(3), b(5), ios'//new_line('a')// &
            '  integer, parameter :: u = 20'//new_line('a')// &
            '  integer(1) :: bytes(200), c1'//new_line('a')// &
            '  integer(2) :: h'//new_line('a')// &
            '  integer(8) :: k'//new_line('a')// &
            '  real :: x'//new_line('a')// &
            '  real(8) :: d, r(2)'//new_line('a')// &
            '  logical :: t'//new_line('a')// &
            '  character(len=5) :: s'//new_line('a')// &
            '  character(len=40) :: msg'//new_line('a')// &
            '  i = 42; a = [1, 2, 3]; k = 1234567890123_8; x = 1.5; d = -2.25d0'//new_line('a')// &
            '  r = [3.5d0, 4.5d0]; t = .true.; s = ''hello''; h = -7; c1 = 9'//new_line('a')// &
            '  open (u, file='''//seq//''', form=''unformatted'', status=''replace'')'//new_line('a')// &
            '  write (u) i, a, k'//new_line('a')// &
            '  write (u) x, d, r, h, c1'//new_line('a')// &
            '  write (u) t, s, i + 1, 2.0*x'//new_line('a')// &
            '  write (u)'//new_line('a')// &
            '  write (u) (a(j), j = 3, 1, -1), a(2:3)'//new_line('a')// &
            '  close (u)'//new_line('a')// &
            '  open (u, file='''//seq//''', access=''stream'', form=''unformatted'', status=''old'')'//new_line('a')// &
            '  bytes = 0'//new_line('a')// &
            '  read (u, iostat=ios) bytes'//new_line('a')// &
            '  print *, ''eof on dump'', ios < 0'//new_line('a')// &
            '  print ''(20i4)'', bytes(1:120)'//new_line('a')// &
            '  close (u)'//new_line('a')// &
            '  open (u, file='''//seq//''', form=''unformatted'', status=''old'')'//new_line('a')// &
            '  read (u) i, a, k'//new_line('a')// &
            '  print *, i, a, k'//new_line('a')// &
            '  read (u) x, d, r, h, c1'//new_line('a')// &
            '  print *, x, d, r, h, c1'//new_line('a')// &
            '  read (u) t, s'//new_line('a')// &
            '  print *, t, s'//new_line('a')// &
            '  read (u)'//new_line('a')// &
            '  read (u) b'//new_line('a')// &
            '  print *, b'//new_line('a')// &
            '  read (u, iostat=ios, iomsg=msg) i'//new_line('a')// &
            '  print *, ''end'', ios'//new_line('a')// &
            '  rewind (u)'//new_line('a')// &
            '  read (u) i'//new_line('a')// &
            '  print *, ''first'', i'//new_line('a')// &
            '  read (u, iostat=ios) x, d, r, h, c1, i'//new_line('a')// &
            '  print *, ''short'', ios > 0'//new_line('a')// &
            '  close (u)'//new_line('a')// &
            '  open (u, file='''//str//''', access=''stream'', form=''unformatted'', status=''replace'')'//new_line('a')// &
            '  write (u) i, x, s'//new_line('a')// &
            '  write (u) d, a'//new_line('a')// &
            '  close (u)'//new_line('a')// &
            '  open (u, file='''//str//''', access=''stream'', form=''unformatted'', status=''old'')'//new_line('a')// &
            '  bytes = 0'//new_line('a')// &
            '  read (u, iostat=ios) bytes'//new_line('a')// &
            '  print ''(20i4)'', bytes(1:40)'//new_line('a')// &
            '  rewind (u)'//new_line('a')// &
            '  read (u) i, x, s'//new_line('a')// &
            '  read (u) d, a'//new_line('a')// &
            '  print *, i, x, s, d, a'//new_line('a')// &
            '  read (u, end=10) i'//new_line('a')// &
            '  print *, ''no end'''//new_line('a')// &
            '10 close (u, status=''delete'')'//new_line('a')// &
            '  open (u, file='''//seq//''', status=''old'')'//new_line('a')// &
            '  close (u, status=''delete'')'//new_line('a')// &
            'end program ut'

        test_unformatted_gfortran_layout = expect_output_matches_gfortran( &
            source, 'file_unit_unformatted_layout')
    end function test_unformatted_gfortran_layout

    ! A logical item takes the storage size of its kind, and an
    ! ASYNCHRONOUS= transfer completes like a synchronous one.
    logical function test_unformatted_logical_kinds()
        character(len=:), allocatable :: source, str

        str = scratch_path('ffc_fui_uf_logical.bin')
        source = &
            'program ul'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer, parameter :: u = 21'//new_line('a')// &
            '  logical(1) :: a1'//new_line('a')// &
            '  logical(2) :: a2'//new_line('a')// &
            '  logical(8) :: a8'//new_line('a')// &
            '  logical :: a4'//new_line('a')// &
            '  integer(1) :: bytes(20)'//new_line('a')// &
            '  integer :: ios, sz'//new_line('a')// &
            '  a1 = .true.; a2 = .true.; a4 = .false.; a8 = .true.'//new_line('a')// &
            '  open (u, file='''//str//''', access=''stream'', form=''unformatted'', &'//new_line('a')// &
            '        status=''replace'', asynchronous=''yes'')'//new_line('a')// &
            '  write (u) a1, a2'//new_line('a')// &
            '  write (u, asynchronous=''yes'') a4, a8'//new_line('a')// &
            '  close (u)'//new_line('a')// &
            '  inquire (file='''//str//''', size=sz)'//new_line('a')// &
            '  print *, sz'//new_line('a')// &
            '  open (u, file='''//str//''', access=''stream'', form=''unformatted'', status=''old'')'//new_line('a')// &
            '  bytes = 0'//new_line('a')// &
            '  read (u, iostat=ios) bytes'//new_line('a')// &
            '  print ''(20i3)'', bytes(1:15)'//new_line('a')// &
            '  close (u, status=''delete'')'//new_line('a')// &
            'end program ul'

        test_unformatted_logical_kinds = expect_output_matches_gfortran( &
            source, 'file_unit_unformatted_logical')
    end function test_unformatted_logical_kinds

end subroutine case_test_session_file_unit_io_compiler
