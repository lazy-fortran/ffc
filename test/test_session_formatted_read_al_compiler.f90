! fo: dispatcher
module ffc_case_test_session_formatted_read_al_compiler
    implicit none
    private
    public :: case_test_session_formatted_read_al_compiler
    interface
        subroutine case_test_session_formatted_read_al_compiler()
        end subroutine case_test_session_formatted_read_al_compiler
    end interface
end module ffc_case_test_session_formatted_read_al_compiler

subroutine case_test_session_formatted_read_al_compiler()
    ! Fixed-width A and L edit descriptors on a formatted file-unit READ
    ! (#434). Values and IOSTAT classifications match gfortran.
    use ffc_test_support, only: scratch_path, expect_output
    implicit none
    save

    character(len=1), parameter :: q = achar(39)
    character(len=:), allocatable :: data_path
    logical :: all_passed

    data_path = scratch_path('ffc_formatted_read_al.dat')

    print *, '=== direct session formatted-read A/L compiler test ==='

    call write_fixture()

    all_passed = .true.
    if (.not. test_read_al_fields()) all_passed = .false.
    if (.not. test_read_al_groups()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: formatted A/L file-unit read lowers through direct session'

contains

    subroutine write_fixture()
        ! Records: an A field followed by an L field, then a malformed
        ! logical field. The file ends after three records, so a fourth
        ! READ hits end-of-file.
        integer :: unit

        open (newunit=unit, file=data_path, status='replace', action='write')
        write (unit, '(A)') 'abcdefT '
        write (unit, '(A)') 'xy  F'
        write (unit, '(A)') 'ab ?? '
        close (unit)
    end subroutine write_fixture

    logical function test_read_al_fields()
        character(len=*), parameter :: nl = new_line('a')
        character(len=:), allocatable :: source

        source = 'program main'//nl// &
                 '  integer :: u, ios'//nl// &
                 '  character(len=6) :: a1'//nl// &
                 '  character(len=4) :: a2'//nl// &
                 '  logical :: l1, l2'//nl// &
                 '  open(newunit=u, file='//q//data_path//q// &
                 ', status='//q//'old'//q//')'//nl// &
                 '  read(u, '//q//'(A6,L2)'//q//') a1, l1'//nl// &
                 '  read(u, '//q//'(A2,L3)'//q//') a2, l2'//nl// &
                 '  print *, a1'//nl// &
                 '  print *, l1'//nl// &
                 '  print *, a2'//nl// &
                 '  print *, l2'//nl// &
                 '  read(u, '//q//'(A2,L3)'//q//', iostat=ios) a2, l2'//nl// &
                 '  if (ios /= 0) print *, '//q//'BADL'//q//nl// &
                 '  read(u, '//q//'(A2,L3)'//q//', iostat=ios) a2, l2'//nl// &
                 '  if (ios /= 0) print *, '//q//'EOFR'//q//nl// &
                 '  close(u)'//nl// &
                 'end program main'

        test_read_al_fields = expect_output(source, &
            ' abcdef'//nl// &
            ' T'//nl// &
            ' xy  '//nl// &
            ' F'//nl// &
            ' BADL'//nl// &
            ' EOFR'//nl, &
            scratch_path('ffc_formatted_read_al'))
    end function test_read_al_fields

    logical function test_read_al_groups()
        character(len=*), parameter :: nl = new_line('a')
        character(len=:), allocatable :: source

        source = 'program main'//nl// &
                 '  integer :: u'//nl// &
                 '  character(len=4) :: a1, a2, a3'//nl// &
                 '  open(newunit=u, file='//q//data_path//q// &
                 ', status='//q//'old'//q//')'//nl// &
                 '  read(u, '//q//'(2(A2),A2)'//q//') a1, a2, a3'//nl// &
                 '  print *, a1'//nl// &
                 '  print *, a2'//nl// &
                 '  print *, a3'//nl// &
                 '  close(u)'//nl// &
                 'end program main'

        test_read_al_groups = expect_output(source, &
            ' ab  '//nl//' cd  '//nl//' ef  '//nl, &
            scratch_path('ffc_formatted_read_al_groups'))
    end function test_read_al_groups

end subroutine case_test_session_formatted_read_al_compiler
