! fo: dispatcher
module ffc_case_test_session_inquire_compiler
    implicit none
    private
    public :: case_test_session_inquire_compiler
    interface
        subroutine case_test_session_inquire_compiler()
        end subroutine case_test_session_inquire_compiler
    end interface
end module ffc_case_test_session_inquire_compiler

subroutine case_test_session_inquire_compiler()
    ! Minimal INQUIRE: exist=, opened=, and iostat= on file= and unit=.
    use ffc_test_support, only: scratch_path, expect_output
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session inquire compiler test ==='

    all_passed = .true.
    if (.not. test_inquire_file_exist()) all_passed = .false.
    if (.not. test_inquire_two_files_exist()) all_passed = .false.
    if (.not. test_inquire_unit_opened()) all_passed = .false.
    if (.not. test_inquire_size_and_unformatted()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: inquire lowers through direct LIRIC session'

contains

    ! Two file= exist= inquiries in the same program: a regression guard. A
    ! guarded fopen()/fclose() probes existence instead of access(2); two
    ! back-to-back access(2) calls compared against 0 collapsed onto one
    ! shared comparison result in the LIRIC backend.
    logical function test_inquire_file_exist()
        character(len=:), allocatable :: source

        source = &
            'program main'//new_line('a')// &
            '  logical :: e1, e2'//new_line('a')// &
            '  integer :: u, ios'//new_line('a')// &
            "  open(newunit=u, file='"//scratch_path("ffc_inquire_exist.dat")//"', status='replace')"// &
            new_line('a')// &
            '  close(u)'//new_line('a')// &
            "  inquire(file='"//scratch_path("ffc_inquire_exist.dat")//"', exist=e1, iostat=ios)"// &
            new_line('a')// &
            "  inquire(file='"//scratch_path("ffc_inquire_missing.dat")//"', exist=e2)"// &
            new_line('a')// &
            '  print *, e1, e2, ios'//new_line('a')// &
            'end program main'

        test_inquire_file_exist = expect_output( &
            source, ' T F           0'//new_line('a'), &
            scratch_path('ffc_session_inquire_exist'))
    end function test_inquire_file_exist

    logical function test_inquire_two_files_exist()
        character(len=:), allocatable :: source

        source = &
            'program main'//new_line('a')// &
            '  logical :: e1, e2'//new_line('a')// &
            '  integer :: u1, u2'//new_line('a')// &
            "  open(newunit=u1, file='"//scratch_path("ffc_inquire_a.dat")//"', status='replace')"// &
            new_line('a')// &
            '  close(u1)'//new_line('a')// &
            "  open(newunit=u2, file='"//scratch_path("ffc_inquire_b.dat")//"', status='replace')"// &
            new_line('a')// &
            '  close(u2)'//new_line('a')// &
            "  inquire(file='"//scratch_path("ffc_inquire_a.dat")//"', exist=e1)"//new_line('a')// &
            "  inquire(file='"//scratch_path("ffc_inquire_missing2.dat")//"', exist=e2)"// &
            new_line('a')// &
            '  print *, e1, e2'//new_line('a')// &
            'end program main'

        test_inquire_two_files_exist = expect_output( &
            source, ' T F'//new_line('a'), scratch_path('ffc_session_inquire_two_files'))
    end function test_inquire_two_files_exist

    logical function test_inquire_unit_opened()
        character(len=:), allocatable :: source

        source = &
            'program main'//new_line('a')// &
            '  logical :: before, after'//new_line('a')// &
            '  integer :: u'//new_line('a')// &
            '  u = 33'//new_line('a')// &
            '  inquire(unit=u, opened=before)'//new_line('a')// &
            "  open(u, file='"//scratch_path("ffc_inquire_unit.dat")//"', status='replace')"// &
            new_line('a')// &
            '  inquire(unit=u, opened=after)'//new_line('a')// &
            '  close(u)'//new_line('a')// &
            '  print *, before, after'//new_line('a')// &
            'end program main'

        test_inquire_unit_opened = expect_output( &
            source, ' F T'//new_line('a'), scratch_path('ffc_session_inquire_unit'))
    end function test_inquire_unit_opened

    logical function test_inquire_size_and_unformatted()
        character(len=:), allocatable :: source

        source = &
            'program main'//new_line('a')// &
            '  integer :: u, from_unit, from_file, value'//new_line('a')// &
            '  value = 42'//new_line('a')// &
            "  open(unit=77, file='"//scratch_path("ffc_inquire_size.dat")//"', status='replace', access='stream')"// &
            new_line('a')// &
            '  write(77) value'//new_line('a')// &
            '  inquire(unit=77, size=from_unit)'//new_line('a')// &
            '  close(77)'//new_line('a')// &
            "  inquire(file='"//scratch_path("ffc_inquire_size.dat")//"', size=from_file)"// &
            new_line('a')// &
            '  print *, from_unit, from_file'//new_line('a')// &
            'end program main'

        test_inquire_size_and_unformatted = expect_output( &
            source, '           4           4'//new_line('a'), &
            scratch_path('ffc_session_inquire_size'))
    end function test_inquire_size_and_unformatted

end subroutine case_test_session_inquire_compiler
