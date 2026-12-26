! The files of a program. They come as one archive in the tar format (POSIX, ustar), because a job of FortOS has one input.
module c_files
  use buffers, only: buffer, open_buffer, put_byte_to
  use names, only: enter_name
  use c_words, only: words
  implicit none
  private
  public :: text, file_count, file_name, file_first, file_last, read_archive, file_with_name, other_name

  type(buffer) :: text                               ! the whole archive
  integer, parameter :: file_limit = 40000
  integer :: file_count
  integer :: file_name(file_limit), file_first(file_limit), file_last(file_limit)    ! place of its bytes in text
  integer :: first_name                              ! the names of the files follow each other
  integer :: other_names                             ! names given by #line. They follow the files in file_name

contains

  subroutine read_archive()
    external :: get_byte
    integer :: byte, header, length, i, n, kind
    call open_buffer(text, 1000000)
    call get_byte(byte)
    do while (byte >= 0)
      call put_byte_to(text, byte)
      call get_byte(byte)
    end do
    file_count = 0
    other_names = 0
    first_name = words%count + 1
    header = 0
    do while (header + 512 <= text%length)
      if (ichar(text%c(header + 1)) == 0) exit
      length = 0
      do i = header + 125, header + 135              ! octal digits
        if (text%c(i) >= '0' .and. text%c(i) <= '7') length = 8*length + ichar(text%c(i)) - 48
      end do
      kind = ichar(text%c(header + 157))
      if ((kind == 48 .or. kind == 0) .and. file_count < file_limit) then
        call enter_path(header, n)
        if (n == first_name + file_count) then       ! of two files with the same name, the first one counts
          file_count = file_count + 1
          file_name(file_count) = n
          file_first(file_count) = header + 513
          file_last(file_count) = header + 512 + length
        end if
      end if
      header = header + 512 + 512*((length + 511)/512)
    end do
  end subroutine read_archive

  subroutine enter_path(header, n)                   ! the name can have a first part at 346
    integer, intent(in) :: header
    integer, intent(out) :: n
    character(len=1) :: path(300)
    integer :: length, i
    length = 0
    if (ichar(text%c(header + 346)) /= 0) then
      do i = header + 346, header + 500
        if (ichar(text%c(i)) == 0) exit
        length = length + 1
        path(length) = text%c(i)
      end do
      length = length + 1
      path(length) = '/'
    end if
    do i = header + 1, header + 100
      if (ichar(text%c(i)) == 0) exit
      length = length + 1
      path(length) = text%c(i)
    end do
    i = 1
    if (path(1) == '.' .and. path(2) == '/') i = 3
    call enter_name(words, path(i:length), n)
  end subroutine enter_path

  function file_with_name(n) result(f)               ! 0 if there is none
    integer, intent(in) :: n
    integer :: f
    f = n - first_name + 1
    if (f < 1 .or. f > file_count) f = 0
  end function file_with_name

  subroutine other_name(n, f)          ! number for messages, 0 if there are too many
    integer, intent(in) :: n
    integer, intent(out) :: f
    do f = file_count + 1, file_count + other_names
      if (file_name(f) == n) return
    end do
    f = 0
    if (file_count + other_names == file_limit) return
    other_names = other_names + 1
    f = file_count + other_names
    file_name(f) = n
  end subroutine other_name

end module c_files
